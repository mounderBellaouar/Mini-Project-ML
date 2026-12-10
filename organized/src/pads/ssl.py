"""Self-supervised learning: masked (denoising) autoencoder.

Pretext task (no labels): hide a random 30 % of a patient's features (set to the mean, i.e. 0
after standardisation, + small noise) and train a network to rebuild the full vector.
To succeed it must learn how questionnaire answers and smartwatch features depend on each other.
The bottleneck activations are the learned representation ("embedding"); a linear probe
(logistic regression) on the embedding is then trained with only a few labels.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class MaskedAutoencoder:
    def __init__(self, hidden=256, bottleneck=32, mask_ratio=0.3, n_copies=10, noise=0.05,
                 alpha=1e-3, max_iter=150, seed=0):
        self.hidden, self.bottleneck, self.mask_ratio = hidden, bottleneck, mask_ratio
        self.n_copies, self.noise, self.alpha, self.max_iter, self.seed = n_copies, noise, alpha, max_iter, seed

    def _corrupt(self, Xs, rng, ratio=None):
        ratio = self.mask_ratio if ratio is None else ratio
        M = rng.random(Xs.shape) < ratio
        Xc = np.where(M, 0.0, Xs) + self.noise * rng.standard_normal(Xs.shape)
        return Xc, M

    def fit(self, X):
        self.imp_ = SimpleImputer(strategy="median").fit(X)
        self.sc_ = StandardScaler().fit(self.imp_.transform(X))
        Xs = np.clip(self.sc_.transform(self.imp_.transform(X)), -6, 6)
        rng = np.random.default_rng(self.seed)
        inp, tgt = [], []
        for _ in range(self.n_copies):
            Xc, _ = self._corrupt(Xs, rng)
            inp.append(Xc); tgt.append(Xs)
        self.net_ = MLPRegressor(hidden_layer_sizes=(self.hidden, self.bottleneck, self.hidden),
                                 activation="relu", alpha=self.alpha, learning_rate_init=1e-3,
                                 batch_size=64, max_iter=self.max_iter, early_stopping=True,
                                 validation_fraction=0.1, n_iter_no_change=15, random_state=self.seed)
        self.net_.fit(np.vstack(inp), np.vstack(tgt))
        return self

    def standardize(self, X):
        return np.clip(self.sc_.transform(self.imp_.transform(X)), -6, 6)

    def encode(self, X, standardized=False):
        h = X if standardized else self.standardize(X)
        for W, b in zip(self.net_.coefs_[:2], self.net_.intercepts_[:2]):
            h = np.maximum(h @ W + b, 0)
        return h

    def reconstruct_std(self, Xs_in):
        return self.net_.predict(Xs_in)

    def masked_reconstruction(self, X, mask):
        """X: raw rows; mask: bool array (same shape) of hidden features.
        Returns (standardized truth, standardized reconstruction)."""
        Xs = self.standardize(X)
        rec = self.reconstruct_std(np.where(mask, 0.0, Xs))
        return Xs, rec
