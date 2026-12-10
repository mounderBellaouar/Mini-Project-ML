import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, confusion_matrix)


def best_threshold(y, s):
    """Threshold on scores s that maximises balanced accuracy (same rule as cv_threshold_evaluation)."""
    cand = np.unique(s)
    if len(cand) > 200:
        cand = np.quantile(s, np.linspace(0.01, 0.99, 199))
    ba = [balanced_accuracy_score(y, (s >= t).astype(int)) for t in cand]
    return float(cand[int(np.argmax(ba))])


def metrics(y, pred, score=None):
    out = {"bal_acc": balanced_accuracy_score(y, pred),
           "acc": accuracy_score(y, pred),
           "f1_macro": f1_score(y, pred, average="macro"),
           "recall_pd": float(np.mean(pred[y == 1] == 1)) if (y == 1).any() else np.nan,
           "recall_hc": float(np.mean(pred[y == 0] == 0)) if (y == 0).any() else np.nan}
    if score is not None and len(np.unique(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, score)
    return out


def summarize(rows, by):
    """rows: list of dicts with metric columns -> mean ± std per group."""
    df = pd.DataFrame(rows)
    mcols = [c for c in ["bal_acc", "roc_auc", "f1_macro", "acc", "recall_pd", "recall_hc"] if c in df]
    s = df.groupby(by)[mcols].agg(["mean", "std"]).round(3)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


def confusion(y, pred):
    return confusion_matrix(y, pred, labels=[0, 1]).tolist()
