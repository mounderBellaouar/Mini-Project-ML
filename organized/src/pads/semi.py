"""Semi-supervised learning: balanced self-training and co-training (+ helpers).

y uses -1 for unlabeled patients (sklearn convention).

PseudoLabeler with one view  = self-training
PseudoLabeler with two views = co-training (questionnaire view / smartwatch view): each view's
classifier labels the unlabeled patients it is most sure about, and both views learn from them.
At every round the class ratio of the labeled set is kept, so the minority class (HC) is not swamped.
"""
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def prep(n_pca=None, seed=0):
    steps = [SimpleImputer(strategy="median"), StandardScaler()]
    if n_pca:
        steps.append(PCA(n_components=n_pca, random_state=seed))
    return make_pipeline(*steps)


def clinical_clf():
    return LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000)


def watch_clf(seed=0, n_jobs=1):
    return ExtraTreesClassifier(n_estimators=150, min_samples_leaf=2, max_features="sqrt",
                                class_weight="balanced_subsample", n_jobs=n_jobs, random_state=seed)


def prior_threshold(scores, prior):
    """Threshold so that the share of predicted PD equals the (labeled) PD prior."""
    return float(np.quantile(scores, 1 - prior))


class PseudoLabeler:
    def __init__(self, views, clfs, frac=0.12, max_rounds=8):
        self.views, self.clfs, self.frac, self.max_rounds = views, clfs, frac, max_rounds

    def _fit_views(self, X, y, idx):
        self.models_ = [clone(c).fit(X[idx][:, v], y[idx]) for v, c in zip(self.views, self.clfs)]

    def proba(self, X):
        return np.mean([m.predict_proba(X[:, v])[:, 1] for m, v in zip(self.models_, self.views)], axis=0)

    def fit(self, X, y):
        y = np.asarray(y).copy()
        lab = y != -1
        prior = y[lab].mean()
        pool = list(np.where(~lab)[0])
        n_add = max(2, int(round(self.frac * len(pool))))
        n_pos = int(round(n_add * prior)); n_neg = max(1, n_add - n_pos)
        self.history_ = []          # one dict per round: idx added, pseudo label, view
        self.prior_ = prior
        for r in range(self.max_rounds):
            self._fit_views(X, y, np.where(y != -1)[0])
            if not pool:
                break
            added = []
            for vi, (m, v) in enumerate(zip(self.models_, self.views)):
                cand = [i for i in pool if i not in {a for a, _, _ in added}]
                if not cand:
                    break
                p = m.predict_proba(X[cand][:, v])[:, 1]
                order = np.argsort(p)
                neg = [cand[j] for j in order[:n_neg]]
                pos = [cand[j] for j in order[::-1][:n_pos] if cand[j] not in neg]
                added += [(i, 1, vi) for i in pos] + [(i, 0, vi) for i in neg]
            for i, lbl, _ in added:
                y[i] = lbl
            pool = [i for i in pool if y[i] == -1]
            self.history_.append({"round": r + 1, "idx": [a for a, _, _ in added],
                                  "label": [b for _, b, _ in added], "view": [c for _, _, c in added]})
        idx = np.where(y != -1)[0]
        self._fit_views(X, y, idx)
        self.y_final_ = y
        # Threshold from out-of-fold scores on the labeled + pseudo-labeled set: after the rounds almost every
        # training patient was fitted, so in-sample scores are over-confident and would give a far too low threshold.
        oof = np.zeros(len(idx))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(idx, y[idx]):
            ms = [clone(c).fit(X[idx[a]][:, v], y[idx[a]]) for v, c in zip(self.views, self.clfs)]
            oof[b] = np.mean([m.predict_proba(X[idx[b]][:, v])[:, 1] for m, v in zip(ms, self.views)], axis=0)
        self.threshold_ = prior_threshold(oof, prior)
        return self

    def predict(self, X):
        return (self.proba(X) >= self.threshold_).astype(int)


def hide_labels(y, ratio, seed):
    """Keep `ratio` of the labels (stratified), set the others to -1."""
    rng = np.random.default_rng(seed)
    y_semi = np.full(len(y), -1)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        k = max(2, int(round(ratio * len(idx))))
        keep = rng.choice(idx, size=min(k, len(idx)), replace=False)
        y_semi[keep] = c
    return y_semi
