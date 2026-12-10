"""Train the final model of every page and export the data the website shows.

    python deployment/build_models.py          (≈ 5–8 minutes)

Writes
    deployment/models/<page>.joblib     models loaded by app.py
    deployment/static/data/<page>.json  data for the charts of each page
Run the notebooks 10–14 first: this script also reads their result tables.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelPropagation
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from pads import assoc, cluster, data, mil, semi, ssl, weak, evaluation as ev, paths  # noqa: E402

MODELS = HERE / "models"; MODELS.mkdir(exist_ok=True)
JS = HERE / "static" / "data"; JS.mkdir(parents=True, exist_ok=True)
RES = paths.RESULTS
SEED = 42
meta = data.load_meta()
clin, mov, pcat = data.load_clinical(), data.load_movement(), data.load_pca()
_, Y, FOLDS = data.get_task("clinical")
TASK_IDS = data.get_task("clinical")[0].index


def r(x, n=4):
    """round floats recursively for compact JSON"""
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if np.isnan(x):
            return None
        return float(f"{x:.3g}") if 0 < abs(x) < 10 ** -(n - 1) else round(x, n)   # keep tiny values (e.g. γ = 1e-5)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return r(x.tolist(), n)
    if isinstance(x, dict):
        return {str(k): r(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, n) for v in x]
    return x


def dump(name, obj):
    (JS / f"{name}.json").write_text(json.dumps(r(obj), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  wrote static/data/{name}.json  ({(JS / f'{name}.json').stat().st_size / 1e3:.0f} kB)")


def records(df):
    return json.loads(df.to_json(orient="records"))


def step(t):
    print(f"\n=== {t}  [{time.strftime('%H:%M:%S')}]")


# ====================================================================== common
step("common")
nms = data.load_nms_questions()
common = {
    "nms": [{"code": c, "short": data.NMS_SHORT[c], "text": nms[c]} for c in data.NMS_COLS],
    "patients": [{"id": i, "condition": m.condition, "group": m.group, "fold": int(m.fold), "age": int(m.age),
                  "gender": m.gender} for i, m in meta.iterrows()],
    "counts": meta["group"].value_counts().to_dict(),
    "conditions": meta["condition"].value_counts().to_dict(),
}

# ====================================================================== 1. supervised
step("supervised classifiers")
SUP_INPUTS = ["clinical", "movement", "spectrum_pca", "clinical+movement", "clinical+pca"]
SUP_MODELS = {
    "LogReg": LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED),
    "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=SEED),
}
sup_models, sup_oof = {}, {}
for task in data.TASKS:
    for inp in SUP_INPUTS:
        X, y, f = data.get_task(inp, task)
        for mn, base in SUP_MODELS.items():
            pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clone(base))])
            oof = np.zeros(len(y))
            for k in range(5):
                m = clone(pipe).fit(X.values[f != k], y[f != k])
                oof[f == k] = m.predict_proba(X.values[f == k])[:, 1]
            thr = ev.best_threshold(y, oof)
            final = clone(pipe).fit(X.values, y)
            sup_models[(task, inp, mn)] = {"model": final, "threshold": thr, "columns": list(X.columns)}
            sup_oof[f"{task}|{inp}|{mn}"] = {"s": oof.round(4).tolist(), "y": y.tolist(), "thr": thr, "ids": list(X.index)}
        print(f"  {task} {inp}")
joblib.dump(sup_models, MODELS / "supervised.joblib", compress=3)
cvs = pd.read_csv(RES / "cv_results_summary.csv")
cvf = pd.read_csv(RES / "cv_results_per_fold.csv")
# explore: RF importances of the combined models + distributions
explore = {}
for inp in ["clinical+movement", "clinical+pca"]:
    m = sup_models[("PD_vs_HC", inp, "RF")]
    imp = pd.Series(m["model"].named_steps["clf"].feature_importances_, index=m["columns"]).sort_values(ascending=False).head(15)
    X, y, _ = data.get_task(inp)
    explore[inp] = [{"feature": c, "importance": float(v), "PD": X.loc[y == 1, c].round(4).tolist(),
                     "HC": X.loc[y == 0, c].round(4).tolist()} for c, v in imp.items()]
dump("supervised", {"cv": records(cvs), "folds": records(cvf), "oof": sup_oof, "explore": explore,
                    "inputs": {i: data.feature_table(i).shape[1] for i in SUP_INPUTS}})

# ====================================================================== 2. clustering (friend)
step("clinical clustering")
cc = cluster.ClinicalClustering().fit(clin.values)
mds = MDS(n_components=2, dissimilarity="precomputed", random_state=SEED, n_init=2, max_iter=300, normalized_stress="auto")
xy = mds.fit_transform(cc.D_)
groups = meta["group"].values
prof = clin.groupby(cc.labels_)[data.NMS_COLS].mean()
comp = pd.crosstab(cc.labels_, groups)
alt = {}
for meth in ["complete", "average"]:
    a = cluster.ClinicalClustering(method=meth).fit(clin.values)
    alt[meth] = {"silhouette": silhouette_score(cc.D_, a.labels_, metric="precomputed"),
                 "ari": adjusted_rand_score(groups, a.labels_), "sizes": np.bincount(a.labels_).tolist()}
alt["kmedoids"] = {"silhouette": silhouette_score(cc.D_, cc.labels_, metric="precomputed"),
                   "ari": adjusted_rand_score(groups, cc.labels_), "sizes": np.bincount(cc.labels_).tolist()}
joblib.dump({"model": cc, "xy": xy}, MODELS / "clustering.joblib", compress=3)
dump("clustering", {
    "ids": list(meta.index), "xy": xy, "cluster": cc.labels_, "group": groups.tolist(),
    "condition": meta["condition"].tolist(), "age": clin["age"].tolist(), "nms_count": clin[data.NMS_COLS].sum(1).tolist(),
    "medoids": [meta.index[i] for i in cc.medoids_],
    "profile": {"nms": data.NMS_COLS, "short": [data.NMS_SHORT[c] for c in data.NMS_COLS], "values": prof.values,
                "age": clin.groupby(cc.labels_)["age"].mean().tolist(),
                "male": clin.groupby(cc.labels_)["gender"].mean().tolist()},
    "composition": {g: comp[g].tolist() if g in comp else [0] * 3 for g in ["PD", "DD", "HC"]},
    "methods": alt, "stress": float(mds.stress_),
})

# ====================================================================== 3. label propagation (friend)
step("label propagation")
LP_INPUTS = {"clinical": "clinical", "spectrum_pca": "spectrum_pca", "clinical+pca": "B", "clinical+movement": "A"}
lp_models = {}


def lp_thr(s, prior):
    """prior-matching threshold; kNN propagation gives mostly hard 0/1 scores, where the quantile degenerates -> 0.5"""
    q = semi.prior_threshold(s, prior)
    return q if 0.02 < q < 0.98 else 0.5


for inp in LP_INPUTS:
    X, y, f = data.get_task(inp)
    P = semi.prep().fit(X.values)
    ys = semi.hide_labels(y, 0.2, 0)
    lp = LabelPropagation(kernel="knn", n_neighbors=3, max_iter=2000).fit(P.transform(X.values), ys)
    prior = ys[ys != -1].mean()
    s = np.nan_to_num(lp.predict_proba(P.transform(X.values))[:, 1], nan=prior)   # unreachable patients -> prior
    lp_models[inp] = {"prep": P, "model": lp, "threshold": lp_thr(s, prior), "prior": float(prior),
                      "columns": list(X.columns)}
    Z2 = PCA(2, random_state=0).fit_transform(P.transform(X.values))
    lp_models[inp]["xy"] = Z2
joblib.dump(lp_models, MODELS / "label_propagation.joblib", compress=3)
friend = {}
for fname in ["labeled_ratio_comparison", "stability_results", "knn_comparison", "rbf_comparison"]:
    friend[fname] = records(pd.read_csv(RES / f"{fname}.csv"))
sc = pd.read_csv(RES / "semi_supervised_comparison.csv", header=[0, 1], index_col=0)
friend["dataset_comparison"] = [{"dataset": i, **{f"{a} {b}": float(v) for (a, b), v in row.items()}} for i, row in sc.iterrows()]
semi_summ = pd.read_csv(RES / "semi_supervised/cv_summary.csv")
dump("label_propagation", {"friend": friend,
                           "ours": records(semi_summ[semi_summ.method.str.startswith("label")]),
                           "xy": {k: v["xy"] for k, v in lp_models.items()},
                           "y": {k: data.get_task(k)[1].tolist() for k in LP_INPUTS}})

# ====================================================================== 4. association rules
step("association rules")
ass_models = {}
for v, (kind, W) in {"A": ("movement", mov), "B": ("pca", pcat)}.items():
    T, edges = assoc.make_items(clin.loc[TASK_IDS], W.loc[TASK_IDS], kind)
    m = assoc.RuleClassifier().fit(T, Y)
    ass_models[v] = {"model": m, "edges": edges, "kind": kind}
joblib.dump(ass_models, MODELS / "association.joblib", compress=3)
explorer, trans = {}, {}
for v, (kind, W) in {"A": ("movement", mov), "B": ("pca", pcat)}.items():
    T, _ = assoc.make_items(clin, W.loc[clin.index], kind)
    for g in ["PD", "HC", "DD"]:
        T[f"dx={g}"] = (meta.loc[T.index, "group"] == g).values
    freq = assoc.apriori(T, 0.05, 3)
    R = assoc.rules_from_itemsets(freq, list(T.columns), min_conf=0.3, min_lift=1.05)
    dx = R[R.consequent.str.startswith("dx=")]
    rest = R[~R.consequent.str.startswith("dx=")].head(3500)
    R = pd.concat([dx, rest]).reset_index(drop=True)
    items = list(T.columns)
    explorer[v] = {"items": items,
                   "rules": [[[items.index(a) for a in row.antecedent], items.index(row.consequent),
                              round(row.support, 4), round(row.confidence, 4), round(row.lift, 3)] for row in R.itertuples()]}
    trans[v] = [np.where(row)[0].tolist() for row in T.values]
    print(f"  {v}: {len(R)} rules exported")
prev = {}
TA, _ = assoc.make_items(clin, mov.loc[clin.index], "movement")
prev["A"] = TA.groupby(meta.loc[TA.index, "group"].values).mean().T.reindex(columns=["PD", "HC", "DD"])
TB, _ = assoc.make_items(clin, pcat.loc[clin.index], "pca")
prev["B"] = TB.groupby(meta.loc[TB.index, "group"].values).mean().T.reindex(columns=["PD", "HC", "DD"])
dump("association", {"explorer": explorer, "transactions": trans, "groups": meta["group"].tolist(),
                     "prevalence": {v: {"items": list(p.index), "PD": p.PD.tolist(), "HC": p.HC.tolist(), "DD": p.DD.tolist()} for v, p in prev.items()},
                     "cv": records(pd.read_csv(RES / "association_rules/cv_summary_topk.csv")),
                     "n_class_rules": {v: len(m["model"].rules_) for v, m in ass_models.items()},
                     "summaries": list(assoc.MOVEMENT_SUMMARIES)})

# ====================================================================== 5. self-training / co-training
step("self-training & co-training")
semi_models, player = {}, {}
for v, name in data.VERSIONS.items():
    X, y, f = data.get_task(name)
    cv_, wv_ = data.view_columns(name)
    ci = [X.columns.get_loc(c) for c in cv_]; wi = [X.columns.get_loc(c) for c in wv_]
    P = semi.prep().fit(X.values)
    Xp = P.transform(X.values)
    for ratio, keep in [(0.1, "player"), (0.2, "model")]:
        ys = semi.hide_labels(y, ratio, 0)
        st = semi.PseudoLabeler([list(range(Xp.shape[1]))], [semi.watch_clf(0, n_jobs=-1)]).fit(Xp, ys)
        co = semi.PseudoLabeler([ci, wi], [semi.clinical_clf(), semi.watch_clf(0, n_jobs=-1)]).fit(Xp, ys)
        if keep == "model":
            semi_models[v] = {"prep": P, "self": st, "co": co, "columns": list(X.columns), "ratio": ratio}
        else:
            xy = PCA(2, random_state=0).fit_transform(Xp)
            player[v] = {"xy": xy, "y": y.tolist(), "labeled": np.where(ys != -1)[0].tolist(),
                         "labeled_y": ys[ys != -1].tolist(),
                         "self": [{"idx": h["idx"], "label": h["label"]} for h in st.history_],
                         "co": [{"idx": h["idx"], "label": h["label"], "view": h["view"]} for h in co.history_]}
    print(f"  {v} done")
joblib.dump(semi_models, MODELS / "semi.joblib", compress=3)
dump("semi", {"cv": records(semi_summ), "player": player,
              "gain": records(pd.read_csv(RES / "semi_supervised/gain_vs_supervised.csv")),
              "rounds": records(pd.read_csv(RES / "semi_supervised/pseudo_label_rounds.csv"))})

# ====================================================================== 6. weak supervision (labeling functions)
step("weak supervision")
scaler, pca_model = data.spectrum_pca_model()
weak_models, weak_json = {}, {"lfs": {}, "summary": {}, "weights": {}}
for v, name in data.VERSIONS.items():
    X, y, _ = data.get_task(name)
    summ = (weak.movement_summary(mov.loc[X.index]) if v == "A"
            else weak.pca_band_summary(pcat.loc[X.index].values, scaler, pca_model, X.index))
    ctx = weak.context(clin.loc[X.index], summ)
    lfs = weak.lf_set(v); q = weak.fit_quantiles(ctx)
    L = weak.apply_lfs(ctx, lfs, q)
    lm = weak.DawidSkene().fit(L.values)
    cov = (L.values != -1).any(1)
    end = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))
    weak.soft_fit(end, X.values.astype(float), lm.q_, cov)
    s_tr = end.predict_proba(X.values.astype(float))[:, 1]
    thr = float(np.quantile(s_tr, 1 - np.mean(lm.q_[cov] >= .5)))
    weak_models[v] = {"quantiles": q, "label_model": lm, "end": end, "threshold": thr, "columns": list(X.columns)}
    weak_json["lfs"][v] = [{"name": k, "rule": d} for k, (d, _) in lfs.items()]
    weak_json["summary"][v] = records(weak.lf_summary(L, y))
    weak_json["weights"][v] = lm.lf_weights(list(lfs))
    weak_json.setdefault("votes", {})[v] = L.values.tolist()
    weak_json.setdefault("y", {})[v] = y.tolist()
joblib.dump(weak_models, MODELS / "weak.joblib", compress=3)
weak_json["cv"] = records(pd.read_csv(RES / "weak_supervision/cv_summary.csv"))
weak_json["ablation"] = records(pd.read_csv(RES / "weak_supervision/lf_ablation.csv"))
dump("weak", weak_json)

# ====================================================================== 7. multiple-instance learning
step("multiple-instance learning")
YB = dict(zip(TASK_IDS, Y))
mil_models, mil_json = {}, {"oof": {}, "task_auc": {}}
IA = mil.instances_A()
for v in "AB":
    if v == "A":
        idx, F = IA[["id", "task", "wrist"]], IA.drop(columns=["id", "task", "wrist"]).values
    else:
        idx, F = mil.instances_B_raw()
    keep = idx["id"].isin(TASK_IDS).values
    idx, F = idx[keep].reset_index(drop=True), F[keep]
    mdl = mil.MILModel(v).fit(idx, F, YB)
    oof = pd.read_csv(RES / f"multiple_instance/instance_scores_oof_{v}.csv", dtype={"id": str})
    oof["id"] = oof["id"].str.zfill(3)
    bag = oof.groupby("id")["score"].apply(lambda s: np.sort(s.values)[::-1][:mdl.top_k].mean()).loc[TASK_IDS]
    thr = ev.best_threshold(Y, bag.values)
    cm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000))
    c_oof = cross_val_predict(cm, clin.loc[TASK_IDS].values, Y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")[:, 1]
    fus_thr = ev.best_threshold(Y, (bag.values + c_oof) / 2)
    cm.fit(clin.loc[TASK_IDS].values, Y)
    mil_models[v] = {"model": mdl, "threshold": thr, "clinical": cm, "fusion_threshold": fus_thr}
    pv = oof.pivot_table(index="id", columns=["task", "wrist"], values="score")
    mil_json["oof"][v] = {"ids": list(pv.index), "cols": [f"{t}|{w}" for t, w in pv.columns], "values": pv.values.round(3)}
    mil_json["task_auc"][v] = records(pd.read_csv(RES / f"multiple_instance/task_wrist_auc_{v}.csv"))
    print(f"  {v} threshold {thr:.3f}")
joblib.dump(mil_models, MODELS / "mil.joblib", compress=3)
mil_json["cv"] = records(pd.read_csv(RES / "multiple_instance/cv_summary.csv"))
mil_json["y"] = dict(YB)
mil_json["tasks"], mil_json["wrists"] = mil.INST_TASKS, mil.INST_WRISTS
dump("mil", mil_json)

# ====================================================================== 8. self-supervised
step("self-supervised autoencoder")
ssl_models, ssl_json = {}, {"embedding": {}}
for v, name in data.VERSIONS.items():
    full = data.feature_table(name)
    ae = ssl.MaskedAutoencoder(hidden=256 if v == "A" else 128, bottleneck=32, seed=0).fit(full.values)
    E = ae.encode(full.values)
    pos = meta.index.get_indexer(TASK_IDS)
    probes = {}
    for ratio in [0.1, 1.0]:
        ys = semi.hide_labels(Y, ratio, 0) if ratio < 1 else Y
        L = ys != -1
        clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000).fit(E[pos][L], ys[L])
        thr = semi.prior_threshold(clf.predict_proba(E[pos])[:, 1], ys[L].mean())
        probes[ratio] = {"clf": clf, "threshold": thr}
    pca2 = PCA(2, random_state=0).fit(E)
    ssl_models[v] = {"ae": ae, "probes": probes, "columns": list(full.columns), "pca2": pca2}
    ssl_json["embedding"][v] = pca2.transform(E)
    print(f"  {v} epochs {ae.net_.n_iter_}")
joblib.dump(ssl_models, MODELS / "ssl.joblib", compress=3)
ssl_json["groups"] = meta["group"].tolist(); ssl_json["ids"] = list(meta.index)
ssl_json["probe"] = records(pd.read_csv(RES / "self_supervised/linear_probe_summary.csv"))
rec = pd.read_csv(RES / "self_supervised/reconstruction_r2.csv", header=[0, 1], index_col=0)
ssl_json["reconstruction"] = {"ratios": [float(i) for i in rec.index],
                              "A": rec[("R2 hidden values", "A")].tolist(),
                              "B": rec[("R2 hidden values", "B")].tolist()}
cmq = pd.read_csv(RES / "self_supervised/cross_modal_questionnaire_auc.csv")
ssl_json["cross_modal"] = records(cmq)
dump("ssl", ssl_json)

# ====================================================================== leaderboard (home page)
step("leaderboard")
board = []
best = cvs[cvs.task == "PD_vs_HC"].sort_values("bal_acc_tuned_mean", ascending=False).groupby("features").head(1)
for _, row in best.iterrows():
    board.append({"page": "supervised", "paradigm": "Supervised", "method": f"{row.model} on {row.features}",
                  "input": row.features, "bal_acc": row.bal_acc_tuned_mean, "std": row.bal_acc_tuned_std, "auc": row.roc_auc_mean})


def add(page, paradigm, method, df, key_cols, label_col=None):
    for _, row in df.iterrows():
        board.append({"page": page, "paradigm": paradigm, "method": method if label_col is None else f"{method} · {row[label_col]}",
                      "input": row[key_cols], "bal_acc": row.bal_acc_mean, "std": row.bal_acc_std, "auc": row.roc_auc_mean})


a = pd.read_csv(RES / "association_rules/cv_summary.csv")
add("association", "Unsupervised (association)", "Apriori rules + rule classifier", a, "input")
s = semi_summ[(semi_summ.ratio == 0.2) & semi_summ.method.isin(["co-training", "self-training", "label spreading", "label propagation (k=3)"])]
s = s.assign(input=s.version.map(data.VERSIONS))
for _, row in s.iterrows():
    board.append({"page": "label-propagation" if row.method.startswith("label") else "semi", "paradigm": "Semi-supervised (20 % labels)",
                  "method": row.method, "input": row.input, "bal_acc": row.bal_acc_mean, "std": row.bal_acc_std, "auc": row.roc_auc_mean})
w = pd.read_csv(RES / "weak_supervision/cv_summary.csv")
w = w[w.method == "end model ← Dawid-Skene labels"].assign(input=lambda d: d.version.map(data.VERSIONS))
add("weak", "Weakly supervised (no true label)", "Labeling functions → label model → end model", w, "input")
mres = pd.read_csv(RES / "multiple_instance/cv_summary.csv")
mres = mres[mres.method.isin(["MIL top-6 + questionnaire (fusion)", "MIL · top-6 pooling"])].assign(input=lambda d: d.version.map(data.VERSIONS))
add("mil", "Weakly supervised (bag labels)", "Multiple-instance learning", mres, "input", "method")
p = pd.read_csv(RES / "self_supervised/linear_probe_summary.csv")
p = p[(p.representation.str.startswith("self")) & (p.ratio.isin([0.1, 1.0]))].assign(input=lambda d: d.version.map(data.VERSIONS))
for _, row in p.iterrows():
    board.append({"page": "ssl", "paradigm": "Self-supervised", "method": f"masked autoencoder + linear probe ({int(row.ratio * 100)} % labels)",
                  "input": row.input, "bal_acc": row.bal_acc_mean, "std": row.bal_acc_std, "auc": row.roc_auc_mean})
common["leaderboard"] = board
dump("common", common)
print("\nall done")
