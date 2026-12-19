from sklearn.svm import OneClassSVM
from .base import Detector, flat


class OCSVM(Detector):
    def __init__(self):
        self.model = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05)

    def fit(self, X):
        self.model.fit(flat(X))
        return self

    def score(self, X):
        return -self.model.score_samples(flat(X))
