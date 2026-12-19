from sklearn.ensemble import IsolationForest
from .base import Detector, flat


class IForest(Detector):
    def __init__(self, seed):
        self.model = IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)

    def fit(self, X):
        self.model.fit(flat(X))
        return self

    def score(self, X):
        return -self.model.score_samples(flat(X))
