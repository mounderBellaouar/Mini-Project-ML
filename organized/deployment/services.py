"""Model loading, new-patient features and the prediction / interaction logic of every page."""
import io
import sys
import threading
import uuid
import zipfile
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelPropagation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from pads import assoc, data, mil, semi, weak, evaluation as ev  # noqa: E402
from pads import timeseries as ts  # noqa: E402

MODELS = HERE / "models"
MAX_ZIP_BYTES = 40 * 1024 * 1024          # upload limit
MAX_UNZIPPED_BYTES = 80 * 1024 * 1024
_lock = threading.Lock()


@lru_cache(None)
def model(name):
    return joblib.load(MODELS / f"{name}.joblib")


def lab(p, thr):
    return "PD" if p >= thr else "HC"


def f(x):
    x = float(x)
    return None if np.isnan(x) else round(x, 4)


# ====================================================================== patient assembly
class Patient:
    """One patient = encoded questionnaire + (optional) smartwatch representations."""

    def __init__(self, clin, mov=None, pca=None, inst_a=None, inst_b=None, source="none", info=None):
        self.clin, self.mov, self.pca = clin, mov, pca
        self.inst_a, self.inst_b = inst_a, inst_b
        self.source, self.info = source, info or {}

    @property
    def has_watch(self):
        return self.mov is not None

    def table(self, name):
        """1-row DataFrame in the column order of data.feature_table(name)."""
        parts = {"clinical": [self.clin], "movement": [self.mov], "spectrum_pca": [self.pca],
                 "clinical+movement": [self.clin, self.mov], "clinical+pca": [self.clin, self.pca]}[name]
        if any(p is None for p in parts):
            return None
        return pd.concat([p.reset_index(drop=True) for p in parts], axis=1)


UPLOADS = {}          # token -> dict(mov, pca, inst_a, inst_b, info)


def encode_clinical_json(c: dict) -> pd.DataFrame:
    row = {"age": float(c.get("age", 65)), "gender": c.get("gender", "male"), "handedness": c.get("handedness", "right"),
           "appearance_in_kinship": bool(c.get("appearance_in_kinship", False))}
    for q in data.NMS_COLS:
        row[q] = bool(c.get(q, False))
    return data.encode_clinical(pd.DataFrame([row], index=["new"]))


def clinical_json_of(pid):
    raw = data.load_clinical_raw().loc[pid]
    out = {"age": int(raw["age"]), "gender": str(raw["gender"]), "handedness": str(raw["handedness"]),
           "appearance_in_kinship": str(raw["appearance_in_kinship"]) == "True"}
    for q in data.NMS_COLS:
        out[q] = str(raw[q]) == "True"
    return out


@lru_cache(None)
def _inst_tables():
    ia = mil.instances_A()
    ib_idx, ib = mil.instances_B_raw()
    return ia, ib_idx, ib


def watch_of_dataset(pid):
    ia, ib_idx, ib = _inst_tables()
    ma = (ia["id"] == pid).values
    mb = (ib_idx["id"] == pid).values
    return {"mov": data.load_movement().loc[[pid]], "pca": data.load_pca().loc[[pid]],
            "inst_a": (ia.loc[ma, ["id", "task", "wrist"]].reset_index(drop=True), ia.loc[ma].drop(columns=["id", "task", "wrist"]).values),
            "inst_b": (ib_idx[mb].reset_index(drop=True), ib[mb]),
            "info": {"source": f"dataset patient {pid}", "recordings": int(ma.sum())}}


def process_upload(raw: bytes):
    """zip of raw recordings ({id}_{Task}_{Wrist}.txt) -> token."""
    if len(raw) > MAX_ZIP_BYTES:
        raise ValueError("zip larger than 40 MB")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        raise ValueError("not a valid .zip file")
    total, files = 0, {}
    for zi in zf.infolist():
        name = zi.filename.replace("\\", "/").split("/")[-1]
        if zi.is_dir() or not ts.FILE_RE.search(name):
            continue
        total += zi.file_size
        if total > MAX_UNZIPPED_BYTES:
            raise ValueError("unzipped content too large")
        files[name] = zf.read(zi)
    if not files:
        raise ValueError("no recording found: expected files like 001_Relaxed_LeftWrist.txt")
    segs = ts.parse_files(files)
    if not segs:
        raise ValueError("recordings could not be read (expected 7 comma-separated columns: Time, acc_x..gyr_z)")
    mov_cols = data.load_movement().columns
    mov = pd.DataFrame([ts.patient_features(segs, mov_cols)], index=["new"])
    spec = ts.patient_spectrum(segs)
    scaler, pca = data.spectrum_pca_model()
    missing = np.isnan(spec)
    spec[missing] = scaler.mean_[missing]                 # missing recordings -> population mean
    pcs = pca.transform(scaler.transform(spec[None, :]))
    pca_df = pd.DataFrame(pcs, columns=data.load_pca().columns, index=["new"])
    ia_cols = [c for c in _inst_tables()[0].columns if c not in ("id", "task", "wrist")]
    inst = ts.instance_features(segs)
    inst_a = (inst[["task", "wrist"]].assign(id=None)[["id", "task", "wrist"]], inst[ia_cols].values)
    inst_b = mil.spectrum_instances(segs)
    # small preview of one signal for the page
    key = ("Relaxed1", "LeftWrist") if ("Relaxed1", "LeftWrist") in segs else sorted(segs)[0]
    s = segs[key]
    preview = {"task": key[0], "wrist": key[1], "t": (np.arange(0, len(s), 4) / ts.FS).round(2).tolist(),
               "acc_mag": s[::4, 6].round(4).tolist()}
    info = {"source": "uploaded recordings", "files": len(files), "recordings": len(segs),
            "tasks": sorted({t for t, _ in segs}), "missing": 28 - len(segs), "preview": preview}
    token = uuid.uuid4().hex
    with _lock:
        if len(UPLOADS) > 50:
            UPLOADS.pop(next(iter(UPLOADS)))
        UPLOADS[token] = {"mov": mov, "pca": pca_df, "inst_a": inst_a, "inst_b": inst_b, "info": info}
    return token, info


def build_patient(payload: dict) -> Patient:
    clin = encode_clinical_json(payload.get("clinical", {}))
    w = payload.get("watch") or {"type": "none"}
    if w.get("type") == "dataset" and w.get("id") in data.load_meta().index:
        d = watch_of_dataset(w["id"])
    elif w.get("type") == "upload" and w.get("token") in UPLOADS:
        d = UPLOADS[w["token"]]
    else:
        return Patient(clin)
    return Patient(clin, d["mov"].set_axis(["new"]), d["pca"].set_axis(["new"]), d["inst_a"], d["inst_b"],
                   w["type"], d["info"])


# ====================================================================== predictions per page
def predict_supervised(p: Patient):
    M = model("supervised")
    out = []
    for (task, inp, mn), m in M.items():
        X = p.table(inp)
        if X is None:
            continue
        prob = m["model"].predict_proba(X.values.astype(float))[0, 1]
        pos, neg = data.TASKS[task]
        out.append({"task": task, "input": inp, "model": mn, "p": f(prob), "threshold": f(m["threshold"]),
                    "label": pos if prob >= m["threshold"] else neg})
    return {"grid": out}


def predict_clustering(p: Patient):
    M = model("clustering")
    cc, xy = M["model"], M["xy"]
    c, d, D = cc.assign(p.clin.values)
    near = np.argsort(D[0])[:7]
    meta = data.load_meta()
    w = 1 / (D[0][near] + 1e-3)
    pos = (xy[near] * w[:, None]).sum(0) / w.sum()
    return {"cluster": int(c[0]), "distances": [f(x) for x in d[0]], "xy": [f(pos[0]), f(pos[1])],
            "neighbours": [{"id": meta.index[i], "condition": meta.condition.iloc[i], "distance": f(D[0][i]),
                            "cluster": int(cc.labels_[i])} for i in near]}


def predict_label_propagation(p: Patient):
    M = model("label_propagation")
    out = []
    for inp, m in M.items():
        X = p.table(inp)
        if X is None:
            continue
        prob = m["model"].predict_proba(m["prep"].transform(X.values.astype(float)))[0, 1]
        prob = m.get("prior", 0.78) if np.isnan(prob) else prob
        out.append({"input": inp, "p": f(prob), "threshold": f(m["threshold"]), "label": lab(prob, m["threshold"])})
    return {"results": out}


def predict_association(p: Patient):
    if not p.has_watch:
        return {"error": "the association model needs smartwatch data (both versions use movement or PCA items)"}
    M = model("association")
    out = {}
    for v, m in M.items():
        W = p.mov if m["kind"] == "movement" else p.pca
        T, _ = assoc.make_items(p.clin, W, m["kind"], m["edges"])
        clf = m["model"]
        s = clf.score(T)[0]
        out[v] = {"items": [c for c in T.columns if T.iloc[0][c]], "score": f(s), "threshold": f(clf.threshold_),
                  "label": lab(s, clf.threshold_), "rules": clf.explain(T, n=5),
                  "n_matching": int(clf.matches(T)[0].sum())}
    return out


def predict_semi(p: Patient):
    if not p.has_watch:
        return {"error": "co-training needs both views: add smartwatch data"}
    M = model("semi")
    out = {}
    for v, m in M.items():
        X = m["prep"].transform(p.table(data.VERSIONS[v]).values.astype(float))
        st, co = m["self"], m["co"]
        views = [mm.predict_proba(X[:, vv])[0, 1] for mm, vv in zip(co.models_, co.views)]
        ps, pc = st.proba(X)[0], co.proba(X)[0]
        out[v] = {"self": {"p": f(ps), "threshold": f(st.threshold_), "label": lab(ps, st.threshold_)},
                  "co": {"p": f(pc), "threshold": f(co.threshold_), "label": lab(pc, co.threshold_),
                         "questionnaire_view": f(views[0]), "smartwatch_view": f(views[1])},
                  "labeled_share": m["ratio"]}
    return out


def _weak_context(v, clin, mov=None, pca_tab=None):
    if v == "A":
        summ = weak.movement_summary(mov)
    else:
        scaler, pca = data.spectrum_pca_model()
        summ = weak.pca_band_summary(pca_tab.values, scaler, pca, pca_tab.index)
    return weak.context(clin, summ)


def predict_weak(p: Patient):
    if not p.has_watch:
        return {"error": "the labeling functions of both versions read smartwatch data: add it"}
    M = model("weak")
    out = {}
    for v, m in M.items():
        ctx = _weak_context(v, p.clin, p.mov, p.pca)
        lfs = weak.lf_set(v)
        L = weak.apply_lfs(ctx, lfs, m["quantiles"])
        post = m["label_model"].predict_proba(L.values)[0]
        pe = m["end"].predict_proba(p.table(data.VERSIONS[v]).values.astype(float))[0, 1]
        out[v] = {"votes": [{"name": k, "rule": lfs[k][0], "vote": int(L.iloc[0][k])} for k in lfs],
                  "label_model": f(post), "end_model": f(pe), "threshold": f(m["threshold"]),
                  "label": lab(pe, m["threshold"]),
                  "context": {k: f(ctx.iloc[0][k]) for k in ["nms_count", "rest tremor", "postural tremor", "tremor asymmetry", "movement jerk"] if k in ctx}}
    return out


def predict_mil(p: Patient):
    if not p.has_watch:
        return {"error": "multiple-instance learning works on the recordings: add smartwatch data"}
    M = model("mil")
    out = {}
    for v, m in M.items():
        idx, F = p.inst_a if v == "A" else p.inst_b
        idx = idx.copy(); idx["id"] = None
        s = m["model"].instance_scores(idx, F)
        bag = float(np.sort(s)[::-1][: m["model"].top_k].mean())
        pc = m["clinical"].predict_proba(p.clin.values)[0, 1]
        fus = (bag + pc) / 2
        out[v] = {"instances": [{"task": t, "wrist": w, "score": f(x)} for t, w, x in zip(idx["task"], idx["wrist"], s)],
                  "bag": f(bag), "threshold": f(m["threshold"]), "label": lab(bag, m["threshold"]),
                  "clinical": f(pc), "fusion": f(fus), "fusion_threshold": f(m["fusion_threshold"]),
                  "fusion_label": lab(fus, m["fusion_threshold"])}
    return out


def predict_ssl(p: Patient):
    if not p.has_watch:
        return {"error": "both autoencoders take questionnaire + smartwatch: add smartwatch data"}
    M = model("ssl")
    out = {}
    for v, m in M.items():
        X = p.table(data.VERSIONS[v]).values.astype(float)
        E = m["ae"].encode(X)
        res = {}
        for ratio, pr in m["probes"].items():
            pp = pr["clf"].predict_proba(E)[0, 1]
            res[f"{int(ratio * 100)}%"] = {"p": f(pp), "threshold": f(pr["threshold"]), "label": lab(pp, pr["threshold"])}
        xy = m["pca2"].transform(E)[0]
        out[v] = {"probes": res, "xy": [f(xy[0]), f(xy[1])]}
    return out


PREDICTORS = {"supervised": predict_supervised, "clustering": predict_clustering,
              "label-propagation": predict_label_propagation, "association": predict_association,
              "semi": predict_semi, "weak": predict_weak, "mil": predict_mil, "ssl": predict_ssl}


# ====================================================================== live interactions
def run_label_propagation(inp, ratio, k, seed):
    X, y, folds = data.get_task(inp)
    Xv = X.values.astype(float)
    rows = []
    for fo in range(5):
        tr, te = folds != fo, folds == fo
        P = semi.prep().fit(Xv[tr])
        ys = semi.hide_labels(y[tr], ratio, seed * 10 + fo)
        prior = ys[ys != -1].mean()
        lp = LabelPropagation(kernel="knn", n_neighbors=k, max_iter=2000).fit(P.transform(Xv[tr]), ys)
        s_tr = np.nan_to_num(lp.predict_proba(P.transform(Xv[tr]))[:, 1], nan=prior)
        s_te = np.nan_to_num(lp.predict_proba(P.transform(Xv[te]))[:, 1], nan=prior)
        thr = semi.prior_threshold(s_tr, prior)
        rows.append(ev.metrics(y[te], (s_te >= thr).astype(int), s_te))
    df = pd.DataFrame(rows)
    # one transductive run on all patients for the graph view
    P = semi.prep().fit(Xv)
    ys = semi.hide_labels(y, ratio, seed)
    lp = LabelPropagation(kernel="knn", n_neighbors=k, max_iter=2000).fit(P.transform(Xv), ys)
    dist = np.nan_to_num(lp.label_distributions_[:, 1], nan=-1)
    return {"folds": [{k_: f(v) for k_, v in r.items()} for r in rows],
            "mean": {c: f(df[c].mean()) for c in df}, "std": {c: f(df[c].std()) for c in df},
            "labeled": np.where(ys != -1)[0].tolist(), "p": [f(x) for x in dist], "n_iter": int(lp.n_iter_)}


@lru_cache(None)
def _weak_cv_inputs(v):
    name = data.VERSIONS[v]
    X, y, folds = data.get_task(name)
    clin, mov, pt = data.load_clinical(), data.load_movement(), data.load_pca()
    ctx = _weak_context(v, clin.loc[X.index], mov.loc[X.index], pt.loc[X.index])
    return X.values.astype(float), y, folds, ctx


def run_weak(v, lf_names):
    lfs = {k: d for k, d in weak.lf_set(v).items() if k in lf_names}
    if not lfs:
        raise ValueError("switch on at least one labeling function")
    X, y, folds, ctx = _weak_cv_inputs(v)
    out = {"label model": [], "majority vote": [], "end model": []}
    for k in range(5):
        tr, te = folds != k, folds == k
        q = weak.fit_quantiles(ctx[tr])
        Ltr, Lte = weak.apply_lfs(ctx[tr], lfs, q).values, weak.apply_lfs(ctx[te], lfs, q).values
        cov = (Ltr != -1).any(1)
        lm = weak.DawidSkene().fit(Ltr)
        pt = lm.predict_proba(Lte)
        out["label model"].append(ev.metrics(y[te], (pt >= .5).astype(int), pt))
        mv = weak.majority_vote(Lte, .5)
        out["majority vote"].append(ev.metrics(y[te], (mv > .5).astype(int), mv))
        if cov.sum() < 10 or len(np.unique(lm.q_[cov] >= .5)) < 2:
            continue
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
        weak.soft_fit(m, X[tr], lm.q_, cov)
        s_tr, s = m.predict_proba(X[tr])[:, 1], m.predict_proba(X[te])[:, 1]
        thr = np.quantile(s_tr, 1 - np.mean(lm.q_[cov] >= .5))
        out["end model"].append(ev.metrics(y[te], (s >= thr).astype(int), s))
    L_all = weak.apply_lfs(ctx, lfs, weak.fit_quantiles(ctx)).values
    res = {}
    for k_, rows in out.items():
        df = pd.DataFrame(rows)
        res[k_] = {c: f(df[c].mean()) for c in df} if len(df) else None
    res["coverage"] = f((L_all != -1).any(1).mean())
    res["n_lfs"] = len(lfs)
    return res


def ssl_reconstruct(v, Xrow, mode, ratio, seed):
    m = model("ssl")[v]
    cols = m["columns"]
    rng = np.random.default_rng(seed)
    n = len(cols)
    if mode == "questionnaire":
        mask = np.array([c in data.CLIN_COLS for c in cols])
    elif mode == "smartwatch":
        mask = np.array([c not in data.CLIN_COLS for c in cols])
    else:
        mask = rng.random(n) < ratio
    Xs, rec = m["ae"].masked_reconstruction(Xrow, mask[None, :])
    Xs, rec = Xs[0], rec[0]
    mu, sd = m["ae"].sc_.mean_, m["ae"].sc_.scale_
    clin_idx = [cols.index(c) for c in data.CLIN_COLS]
    clinical = [{"name": c, "short": data.NMS_SHORT.get(c, c), "truth": f(Xs[j] * sd[j] + mu[j]),
                 "rec": f(rec[j] * sd[j] + mu[j]), "masked": bool(mask[j])} for c, j in zip(data.CLIN_COLS, clin_idx)]
    w_idx = [j for j, c in enumerate(cols) if c not in data.CLIN_COLS]
    if len(w_idx) > 120:                                   # version A: show a stable sample of features
        w_idx = sorted(np.random.default_rng(0).choice(w_idx, 120, replace=False).tolist())
    watch = [{"name": cols[j], "truth": f(Xs[j]), "rec": f(rec[j]), "masked": bool(mask[j])} for j in w_idx]
    r2 = r2_score(Xs[mask], rec[mask]) if mask.sum() > 1 else None
    err_mean = float(np.mean((Xs[mask]) ** 2)) if mask.sum() else None
    err_ae = float(np.mean((Xs[mask] - rec[mask]) ** 2)) if mask.sum() else None
    return {"clinical": clinical, "watch": watch, "n_masked": int(mask.sum()), "n": n,
            "r2": f(r2) if r2 is not None else None, "mse_ae": f(err_ae) if err_ae else None,
            "mse_mean": f(err_mean) if err_mean else None}
