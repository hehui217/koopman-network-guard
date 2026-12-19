import numpy as np
from .base import Detector, flat


class DMD(Detector):
    """Truncated linear least squares on adjacent flattened snapshots."""
    def fit(self, X):
        x = flat(X).astype(np.float64)
        u, s, vh = np.linalg.svd(x[:-1], full_matrices=False)
        self.rank = min(16, int((s > s[0] * 1e-8).sum()))
        self.left = vh[:self.rank].T
        self.right = (u[:, :self.rank].T @ x[1:]) / s[:self.rank, None]
        return self

    def score(self, X):
        x = flat(X)
        err = x[1:] - x[:-1] @ self.left @ self.right
        return np.r_[0., np.mean(err ** 2, axis=1)]
