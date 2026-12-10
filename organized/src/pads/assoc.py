"""Association rules (Apriori) + a rule-based classifier (CBA / CMAR style).

Each patient becomes a *transaction*: a set of items such as
    "smell/taste loss", "age 70+", "rest tremor=high", "PC3=low", "dx=PD"
Apriori finds frequent itemsets; rules A -> B are kept by support, confidence and lift.
For classification, rules whose consequent is the diagnosis are scored with their lift.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from .data import NMS_COLS, NMS_SHORT

# ------------------------------------------------------------------ movement summaries
_REST = ["Relaxed1", "Relaxed2", "RelaxedTask1", "RelaxedTask2"]
_HOLD = ["StretchHold", "HoldWeight", "LiftHold", "CrossArms"]
_VOL = ["DrinkGlas", "TouchNose", "PointFinger", "TouchIndex"]
_ALL = _REST + _HOLD + _VOL + ["Entrainment1", "Entrainment2"]
_W = ["LeftWrist", "RightWrist"]

MOVEMENT_SUMMARIES = {
    "rest tremor": [f"{t}_{w}_acc_mag_log_abs_4_6" for t in _REST for w in _W],
    "postural tremor": [f"{t}_{w}_acc_mag_log_abs_7_12" for t in _HOLD for w in _W],
    "movement jerk": [f"{t}_{w}_gyr_mag_jerk_rms" for t in _VOL for w in _W],
    "activity level": [f"{t}_{w}_acc_mag_log_rms" for t in _ALL for w in _W],
    "rhythmicity": [f"Entrainment{i}_{w}_acc_mag_ac_peak" for i in (1, 2) for w in _W],
    "tremor asymmetry": [f"asym_{t}_acc_mag_log_abs_4_6" for t in _ALL],
    "rest dominant freq": [f"{t}_{w}_acc_mag_dom_freq" for t in _REST for w in _W],
    "spectral entropy": [f"{t}_{w}_acc_mag_spec_ent" for t in _ALL for w in _W],
}
N_PCS = 10


def movement_summary(mov: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({k: mov[v].mean(axis=1) for k, v in MOVEMENT_SUMMARIES.items()}, index=mov.index)


# ------------------------------------------------------------------ items
def _levels(x: pd.Series, edges):
    lev = np.where(x <= edges[0], "low", np.where(x <= edges[1], "mid", "high"))
    return pd.Series(lev, index=x.index)


def make_items(clin: pd.DataFrame, watch: pd.DataFrame = None, kind: str = "clinical", edges=None):
    """clin: encoded clinical (pads.data.encode_clinical); watch: movement table (kind='movement')
    or spectrum PCA table (kind='pca').  edges: tertile edges from training data (None = fit here).
    Returns (bool DataFrame of items, edges)."""
    items = {}
    age = clin["age"]
    items["age <55"] = age < 55
    items["age 55-69"] = (age >= 55) & (age < 70)
    items["age 70+"] = age >= 70
    items["male"] = clin["gender"] == 1
    items["female"] = clin["gender"] == 0
    items["family history"] = clin["appearance_in_kinship"] == 1
    n = clin[NMS_COLS].sum(axis=1)
    items["NMS burden 0-2"] = n <= 2
    items["NMS burden 3-7"] = (n >= 3) & (n <= 7)
    items["NMS burden 8+"] = n >= 8
    for c in NMS_COLS:
        items[NMS_SHORT[c]] = clin[c] == 1

    if watch is not None:
        if kind == "movement":
            summ = movement_summary(watch)
        else:
            summ = watch[[f"spec_PC{i}" for i in range(1, N_PCS + 1)]].rename(columns=lambda c: c.replace("spec_", ""))
        if edges is None:
            edges = {c: np.quantile(summ[c], [1 / 3, 2 / 3]).tolist() for c in summ}
        for c in summ:
            lev = _levels(summ[c], edges[c])
            for l in ("low", "mid", "high"):
                items[f"{c}={l}"] = lev == l
    T = pd.DataFrame(items, index=clin.index).fillna(False).astype(bool)
    return T, edges


# ------------------------------------------------------------------ apriori
def apriori(T: pd.DataFrame, min_support=0.1, max_len=3):
    """Frequent itemsets. Returns dict {tuple(item idx): support}."""
    X = T.values
    n = len(X)
    sup1 = X.mean(0)
    level = {(j,): X[:, j] for j in np.where(sup1 >= min_support)[0]}
    freq = {k: float(v.mean()) for k, v in level.items()}
    for _ in range(2, max_len + 1):
        keys = sorted(level)
        nxt = {}
        for a_i in range(len(keys)):
            a = keys[a_i]
            for b in keys[a_i + 1:]:
                if a[:-1] != b[:-1]:
                    break
                cand = a + (b[-1],)
                if any(tuple(s) not in level for s in combinations(cand, len(cand) - 1)):
                    continue
                mask = level[a] & X[:, b[-1]]
                s = mask.sum() / n
                if s >= min_support:
                    nxt[cand] = mask
                    freq[cand] = float(s)
        if not nxt:
            break
        level = nxt
    return freq


def rules_from_itemsets(freq: dict, names, min_conf=0.6, min_lift=1.0):
    """All rules A -> b with a single consequent item."""
    rows = []
    for iset, s in freq.items():
        if len(iset) < 2:
            continue
        for b in iset:
            a = tuple(i for i in iset if i != b)
            conf = s / freq[a]
            lift = conf / freq[(b,)]
            if conf >= min_conf and lift >= min_lift:
                rows.append({"antecedent": [names[i] for i in a], "consequent": names[b],
                             "support": s, "confidence": conf, "lift": lift, "length": len(a)})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    return df


# ------------------------------------------------------------------ class rules + classifier
class RuleClassifier:
    """Class association rules A -> class; a patient is scored by the mean lift of the top-k
    matching rules of each class (CMAR-like), score = s_PD / (s_PD + s_HC)."""

    def __init__(self, min_support=0.04, max_len=3, min_count=5, top_k=5, min_lift=1.05):
        self.min_support, self.max_len, self.min_count = min_support, max_len, min_count
        self.top_k, self.min_lift = top_k, min_lift

    def fit(self, T: pd.DataFrame, y):
        y = np.asarray(y)
        self.items_ = list(T.columns)
        freq = apriori(T, self.min_support, self.max_len)
        X = T.values
        prior = {1: y.mean(), 0: 1 - y.mean()}
        rows = []
        for iset in freq:
            m = X[:, list(iset)].all(1)
            cnt = m.sum()
            for c in (0, 1):
                k = (y[m] == c).sum()
                conf = k / cnt
                lift = conf / prior[c]
                if k >= self.min_count and lift >= self.min_lift:
                    rows.append({"antecedent": [self.items_[i] for i in iset], "idx": list(iset),
                                 "cls": c, "support": k / len(y), "confidence": conf, "lift": lift,
                                 "count": int(k), "length": len(iset)})
        R = pd.DataFrame(rows).sort_values(["confidence", "support", "length"],
                                           ascending=[False, False, True]).reset_index(drop=True)
        self.rules_ = R
        self.R_ = np.zeros((len(R), len(self.items_)), dtype=np.int16)
        for r, idx in enumerate(R["idx"]):
            self.R_[r, idx] = 1
        self.len_ = self.R_.sum(1)
        tr = self.score(T)
        from .evaluation import best_threshold
        self.threshold_ = best_threshold(y, tr)
        return self

    def matches(self, T: pd.DataFrame):
        X = T[self.items_].values.astype(np.int16)
        return (X @ self.R_.T) == self.len_          # (n_patients, n_rules)

    def score(self, T: pd.DataFrame):
        M = self.matches(T)
        lift, cls = self.rules_["lift"].values, self.rules_["cls"].values
        out = np.zeros(len(T))
        for i in range(len(T)):
            s = {}
            for c in (0, 1):
                l = lift[M[i] & (cls == c)][: self.top_k]      # rules already sorted by confidence
                s[c] = l.mean() if len(l) else 1.0
            out[i] = s[1] / (s[1] + s[0])
        return out

    def predict(self, T):
        return (self.score(T) >= self.threshold_).astype(int)

    def explain(self, T_row: pd.DataFrame, n=5):
        """Top matching rules per class for one patient."""
        M = self.matches(T_row)[0]
        R = self.rules_[M]
        out = {}
        for c, name in ((1, "PD"), (0, "HC")):
            r = R[R["cls"] == c].head(n)
            out[name] = [{"if": a, "confidence": round(cf, 3), "lift": round(l, 3), "support": round(s, 3)}
                         for a, cf, l, s in zip(r["antecedent"], r["confidence"], r["lift"], r["support"])]
        return out
