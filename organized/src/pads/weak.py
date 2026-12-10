"""Weak supervision by data programming (Snorkel-style), written from scratch.

1. Labeling functions (LFs): small heuristics from clinical knowledge that vote PD (1), HC (0)
   or abstain (-1). They never look at the true diagnosis.
2. Label model: Dawid–Skene EM learns how reliable every LF is, per class, from the agreements
   and disagreements between LFs alone, and outputs a probabilistic label P(PD) per patient.
3. End model: a normal classifier trained on these probabilistic labels (no true label used).

Version A LFs read the hand-crafted movement features (via pads.assoc.movement_summary);
version B LFs read band powers *reconstructed from the 50 spectrum PCA components*.
"""
import numpy as np
import pandas as pd

from .assoc import movement_summary
from .data import NMS_COLS

ABSTAIN, HC, PD = -1, 0, 1


# ------------------------------------------------------------------ context for the LFs
def pca_band_summary(Z: np.ndarray, scaler, pca, index):
    """50 PCs -> reconstructed log spectrum -> interpretable band powers."""
    from . import timeseries as ts
    S = scaler.inverse_transform(pca.inverse_transform(Z))          # (n, 8400)
    S = S.reshape(len(Z), len(ts.TASKS), len(ts.WRISTS), 6, ts.N_F)  # task, wrist, axis, freq
    acc = S[:, :, :, :3, :]                                         # accelerometer axes
    f = ts.FREQS
    band = lambda lo, hi: acc[..., (f >= lo) & (f < hi)].mean(axis=(-1, -2))   # (n, task, wrist)
    rest_t = [ts.TASKS.index(t) for t in ["Relaxed1", "Relaxed2", "RelaxedTask1", "RelaxedTask2"]]
    hold_t = [ts.TASKS.index(t) for t in ["StretchHold", "HoldWeight", "LiftHold", "CrossArms"]]
    b46, b712 = band(4, 6), band(7, 12)
    return pd.DataFrame({
        "rest tremor": b46[:, rest_t].mean(axis=(1, 2)),
        "postural tremor": b712[:, hold_t].mean(axis=(1, 2)),
        "tremor asymmetry": np.abs(b46[:, rest_t, 0] - b46[:, rest_t, 1]).mean(axis=1),
    }, index=index)


def context(clin: pd.DataFrame, watch_summary: pd.DataFrame = None) -> pd.DataFrame:
    c = clin.copy()
    c["nms_count"] = clin[NMS_COLS].sum(axis=1)
    if watch_summary is not None:
        c = c.join(watch_summary)
    return c


# ------------------------------------------------------------------ labeling functions
def _vote(cond, label):
    return np.where(cond, label, ABSTAIN)


CLINICAL_LFS = {
    "smell_loss":        ("smell/taste loss (NMS_02) → PD", lambda c, q: _vote(c["NMS_02"] == 1, PD)),
    "acting_out_dreams": ("acting out dreams, REM sleep behaviour (NMS_25) → PD", lambda c, q: _vote(c["NMS_25"] == 1, PD)),
    "constipation":      ("constipation (NMS_05) → PD", lambda c, q: _vote(c["NMS_05"] == 1, PD)),
    "drooling":          ("dribbling saliva (NMS_01) → PD", lambda c, q: _vote(c["NMS_01"] == 1, PD)),
    "high_nms_burden":   ("8 or more non-motor symptoms → PD", lambda c, q: _vote(c["nms_count"] >= 8, PD)),
    "low_nms_burden":    ("at most 1 non-motor symptom → HC", lambda c, q: _vote(c["nms_count"] <= 1, HC)),
    "young":             ("younger than 50 → HC", lambda c, q: _vote(c["age"] < 50, HC)),
    "family_history":    ("Parkinson's in the family → PD", lambda c, q: _vote(c["appearance_in_kinship"] == 1, PD)),
}
WATCH_LFS = {
    "rest_tremor":     ("strong rest tremor 4–6 Hz (top 15 %) → PD",
                        lambda c, q: _vote(c["rest tremor"] > q["rest tremor"][0.85], PD)),
    "asymmetry":       ("left/right tremor asymmetry (top 15 %) → PD",
                        lambda c, q: _vote(c["tremor asymmetry"] > q["tremor asymmetry"][0.85], PD)),
    "quiet_hands":     ("very low rest AND postural tremor (bottom 25 %) → HC",
                        lambda c, q: _vote((c["rest tremor"] < q["rest tremor"][0.25])
                                           & (c["postural tremor"] < q["postural tremor"][0.25]), HC)),
}
WATCH_LFS_A = dict(WATCH_LFS, slow_movement=(
    "low jerk in voluntary tasks, bradykinesia (bottom 15 %) → PD",
    lambda c, q: _vote(c["movement jerk"] < q["movement jerk"][0.15], PD)))

QUANTILES = (0.15, 0.25, 0.85)


def lf_set(version):
    return dict(CLINICAL_LFS, **(WATCH_LFS_A if version == "A" else WATCH_LFS))


def fit_quantiles(ctx: pd.DataFrame):
    cols = [c for c in ["rest tremor", "postural tremor", "tremor asymmetry", "movement jerk"] if c in ctx]
    return {c: {qq: float(ctx[c].quantile(qq)) for qq in QUANTILES} for c in cols}


def apply_lfs(ctx: pd.DataFrame, lfs: dict, quant: dict) -> pd.DataFrame:
    return pd.DataFrame({name: f(ctx, quant) for name, (_, f) in lfs.items()}, index=ctx.index).astype(int)


def lf_summary(Lmat: pd.DataFrame, y=None):
    """coverage / overlap / conflict (+ empirical accuracy when y is given, for analysis only)."""
    L = Lmat.values
    voted = L != ABSTAIN
    rows = []
    for j, name in enumerate(Lmat.columns):
        others = np.delete(L, j, axis=1)
        ov = voted[:, j] & (others != ABSTAIN).any(1)
        cf = voted[:, j] & ((others != ABSTAIN) & (others != L[:, [j]])).any(1)
        r = {"lf": name, "polarity": "PD" if (L[voted[:, j], j] == PD).all() else "HC",
             "coverage": voted[:, j].mean(), "overlap": ov.mean(), "conflict": cf.mean()}
        if y is not None and voted[:, j].any():
            r["accuracy"] = (L[voted[:, j], j] == np.asarray(y)[voted[:, j]]).mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ label models
def majority_vote(L: np.ndarray, prior=0.5):
    pd_v, hc_v = (L == PD).sum(1), (L == HC).sum(1)
    p = np.where(pd_v + hc_v == 0, prior, (pd_v + 1e-9) / (pd_v + hc_v + 2e-9))
    return p


class DawidSkene:
    """Class-conditional LF model: P(vote = v | y = c) for v in {abstain, HC, PD}, fitted by EM."""

    def __init__(self, n_iter=100, smooth=1.0):
        self.n_iter, self.smooth = n_iter, smooth

    def fit(self, L: np.ndarray):
        n, m = L.shape
        V = np.stack([(L == v) for v in (ABSTAIN, HC, PD)], axis=-1).astype(float)   # (n, m, 3)
        q = majority_vote(L, 0.5)
        q = np.clip(q, 0.05, 0.95)
        for _ in range(self.n_iter):
            Q = np.stack([1 - q, q], 1)                                   # (n, 2)
            self.prior_ = Q.mean(0)
            cnt = np.einsum("nc,nmv->cmv", Q, V) + self.smooth             # (2, m, 3)
            self.theta_ = cnt / cnt.sum(-1, keepdims=True)
            q_new = self._posterior(V)
            if np.abs(q_new - q).max() < 1e-6:
                q = q_new
                break
            q = q_new
        self.q_ = q
        return self

    def _posterior(self, V):
        logp = np.log(self.prior_)[None, :] + np.einsum("nmv,cmv->nc", V, np.log(self.theta_))
        logp -= logp.max(1, keepdims=True)
        p = np.exp(logp)
        return p[:, 1] / p.sum(1)

    def predict_proba(self, L: np.ndarray):
        V = np.stack([(L == v) for v in (ABSTAIN, HC, PD)], axis=-1).astype(float)
        return self._posterior(V)

    def lf_weights(self, names):
        """log-likelihood ratio of a vote: how much each LF moves the posterior."""
        out = {}
        for j, nme in enumerate(names):
            pdv = np.log(self.theta_[1, j, 2] / self.theta_[0, j, 2])
            hcv = np.log(self.theta_[1, j, 1] / self.theta_[0, j, 1])
            out[nme] = {"vote_PD": float(pdv), "vote_HC": float(hcv),
                        "P(vote|PD)": float(1 - self.theta_[1, j, 0]), "P(vote|HC)": float(1 - self.theta_[0, j, 0])}
        return out


def soft_fit(clf, X, p, mask=None):
    """Train on probabilistic labels: each patient twice, as PD (weight p) and HC (weight 1-p)."""
    if mask is not None:
        X, p = X[mask], p[mask]
    X2 = np.vstack([X, X])
    y2 = np.r_[np.ones(len(X)), np.zeros(len(X))].astype(int)
    w2 = np.r_[p, 1 - p]
    # balance the two classes by their total weight (like class_weight='balanced')
    w_pd, w_hc = w2[y2 == 1].sum(), w2[y2 == 0].sum()
    w2 = np.where(y2 == 1, w2 / w_pd, w2 / w_hc) * len(X)
    if hasattr(clf, "steps"):                       # Pipeline: route the weights to the last step
        return clf.fit(X2, y2, **{f"{clf.steps[-1][0]}__sample_weight": w2})
    return clf.fit(X2, y2, sample_weight=w2)
