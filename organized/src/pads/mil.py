"""Multiple-instance learning (inexact weak supervision).

A patient is a *bag* of 28 instances = 14 tasks x 2 wrists. Only the bag has a label
(PD / HC); we do not know which recordings actually show the disease.

Instance features
    version A: the 34 hand-crafted features of the recording (17 on acc_mag + 17 on gyr_mag)
    version B: PCA (fitted on training instances) of the recording's 300-value log spectrum
+ task one-hot and wrist flag, so one instance model can treat each task differently.

Model (mi-SVM-style refinement with a gradient-boosting instance classifier):
    round 0: every instance inherits its bag label
    round r: in PD bags, instances that look like HC instances are relabelled HC
             (the top `keep` instances of each PD bag always stay PD)
    bag score = mean of the top-k instance scores
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from . import timeseries as ts
from .paths import DATA

INST_TASKS, INST_WRISTS = ts.TASKS, ts.WRISTS


@lru_cache(None)
def instances_A() -> pd.DataFrame:
    """rows: (id, task, wrist) ; 34 feature columns."""
    long = pd.read_csv(DATA / "timeseries/pads_features_long.csv", dtype={"id": str})
    long["id"] = long["id"].str.zfill(3)
    feats = [c for c in long.columns if c not in ("id", "task", "wrist", "channel")]
    w = long.pivot_table(index=["id", "task", "wrist"], columns="channel", values=feats)
    w.columns = [f"{ch}_{f}" for f, ch in w.columns]
    return w.reset_index().sort_values(["id", "task", "wrist"]).reset_index(drop=True)


@lru_cache(None)
def instances_B_raw():
    """(index DataFrame id/task/wrist, spectrum array (n_inst, 300))."""
    from .data import load_log_spectrum
    ids, X = load_log_spectrum()
    n_b = len(INST_TASKS) * len(INST_WRISTS)
    S = X.reshape(len(ids), n_b, ts.SBLOCK).reshape(-1, ts.SBLOCK)
    idx = pd.DataFrame([(i, t, w) for i in ids for t in INST_TASKS for w in INST_WRISTS],
                       columns=["id", "task", "wrist"])
    return idx, S


def spectrum_instances(segs: dict):
    """new patient: segs from timeseries.parse_files -> (index, (n,300) spectra)."""
    keys = sorted(segs)
    idx = pd.DataFrame([(None, t, w) for t, w in keys], columns=["id", "task", "wrist"])
    return idx, np.array([ts.log_spectrum(segs[k]) for k in keys])


def context_columns(idx: pd.DataFrame):
    oh = np.zeros((len(idx), len(INST_TASKS) + 1))
    t = idx["task"].map({t: i for i, t in enumerate(INST_TASKS)}).values
    oh[np.arange(len(idx)), t] = 1
    oh[:, -1] = (idx["wrist"] == "RightWrist").values
    return oh


class MILModel:
    def __init__(self, version="A", n_pca=20, rounds=2, keep=6, top_k=6, seed=0):
        self.version, self.n_pca, self.rounds, self.keep, self.top_k, self.seed = version, n_pca, rounds, keep, top_k, seed

    # -- features
    def _fit_transform_feats(self, F):
        self.scaler_ = StandardScaler().fit(F)
        Fs = self.scaler_.transform(F)
        if self.version == "B":
            self.pca_ = PCA(self.n_pca, random_state=self.seed).fit(Fs)
            Fs = self.pca_.transform(Fs)
        return Fs

    def _transform_feats(self, F):
        Fs = self.scaler_.transform(F)
        return self.pca_.transform(Fs) if self.version == "B" else Fs

    def _design(self, Fs, idx):
        return np.hstack([Fs, context_columns(idx)])

    def _clf(self):
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                                              l2_regularization=1.0, class_weight="balanced",
                                              random_state=self.seed)

    def fit(self, idx, F, bag_y: dict):
        """idx: DataFrame (id, task, wrist); F: instance features; bag_y: {id: 0/1}"""
        Xi = self._design(self._fit_transform_feats(F), idx)
        bag = idx["id"].values
        yb = np.array([bag_y[b] for b in bag])
        yi = yb.copy()
        self.relabel_history_ = []
        for r in range(self.rounds + 1):
            self.clf_ = self._clf().fit(Xi, yi)
            if r == self.rounds:
                break
            s = self.clf_.predict_proba(Xi)[:, 1]
            cut = np.quantile(s[yb == 0], 0.5)         # typical HC instance score
            new = yb.copy()
            for b in np.unique(bag[yb == 1]):
                m = np.where(bag == b)[0]
                order = m[np.argsort(-s[m])]
                low = [i for i in order[self.keep:] if s[i] < cut]
                new[low] = 0
            self.relabel_history_.append(float((new[yb == 1] == 0).mean()))
            yi = new
        return self

    def instance_scores(self, idx, F):
        return self.clf_.predict_proba(self._design(self._transform_feats(F), idx))[:, 1]

    def bag_scores(self, idx, F, agg="topk"):
        s = pd.Series(self.instance_scores(idx, F), index=idx.index)
        g = s.groupby(idx["id"].fillna("new").values)
        if agg == "mean":
            return g.mean()
        if agg == "max":
            return g.max()
        return g.apply(lambda v: np.sort(v.values)[::-1][: self.top_k].mean())
