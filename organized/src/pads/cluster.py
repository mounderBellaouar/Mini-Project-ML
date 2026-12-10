"""Clinical clustering from clinical_clustering_experiments.ipynb (friend's work), re-implemented
without the `gower` package so it can be deployed:

    weighted Gower distance on the 34 clinical features
        age: |a - b| / range          (numeric)
        all others: 0 if equal else 1  (categorical)
        weights: 0.5/4 for the 4 background features, 0.5/30 for each NMS question
    Agglomerative clustering, complete linkage, k = 3
A new patient is assigned to the cluster with the smallest mean Gower distance to its members.
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .data import CLIN_COLS

BACKGROUND = CLIN_COLS[:4]
WEIGHTS = np.array([0.5 / 4 if c in BACKGROUND else 0.5 / 30 for c in CLIN_COLS])


def gower(A, B, age_range):
    """A (n, 34), B (m, 34) encoded clinical -> (n, m) weighted Gower distance."""
    d = np.zeros((len(A), len(B)))
    for j, c in enumerate(CLIN_COLS):
        if c == "age":
            dj = np.abs(A[:, [j]] - B[None, :, j]) / age_range
        else:
            dj = (A[:, [j]] != B[None, :, j]).astype(float)
        d += WEIGHTS[j] * dj
    return d / WEIGHTS.sum()


def kmedoids_fit(D, k, random_state=42, n_init=20, max_iter=100):
    """Same algorithm and seed as the friend's notebook (final saved clustering)."""
    rng = np.random.default_rng(random_state)
    n = D.shape[0]
    best = (np.inf, None, None)
    for _ in range(n_init):
        medoids = rng.choice(n, size=k, replace=False)
        for _ in range(max_iter):
            labels = np.argmin(D[:, medoids], axis=1)
            new = medoids.copy()
            for c in range(k):
                members = np.where(labels == c)[0]
                if len(members):
                    new[c] = members[np.argmin(D[np.ix_(members, members)].sum(1))]
                else:
                    cand = np.setdiff1d(np.arange(n), new)
                    new[c] = cand[np.argmax(D[cand][:, new].min(1))]
            if np.array_equal(new, medoids):
                break
            medoids = new
        fd = D[:, medoids]
        labels = np.argmin(fd, axis=1)
        cost = fd[np.arange(n), labels].sum()
        if cost < best[0]:
            best = (cost, medoids.copy(), labels.copy())
    return best[2], best[1], best[0]


class ClinicalClustering:
    """method='kmedoids' (final model in the notebook) or an agglomerative linkage name."""

    def __init__(self, k=3, method="kmedoids"):
        self.k, self.method = k, method

    def fit(self, Xclin):
        self.X_ = np.asarray(Xclin, dtype=float)
        self.age_range_ = float(np.ptp(self.X_[:, 0]))
        self.D_ = gower(self.X_, self.X_, self.age_range_)
        if self.method == "kmedoids":
            self.labels_, self.medoids_, self.cost_ = kmedoids_fit(self.D_, self.k)
        else:
            self.labels_ = AgglomerativeClustering(n_clusters=self.k, metric="precomputed",
                                                   linkage=self.method).fit_predict(self.D_)
            self.medoids_ = None
        return self

    def assign(self, Xnew):
        """-> (cluster, distance to each cluster (medoid or mean), distances to all patients)"""
        D = gower(np.asarray(Xnew, dtype=float), self.X_, self.age_range_)
        if self.medoids_ is not None:
            d = D[:, self.medoids_]
        else:
            d = np.stack([D[:, self.labels_ == c].mean(1) for c in range(self.k)], 1)
        return d.argmin(1), d, D
