"""Single convention: larger scores indicate more anomalous windows."""
import numpy as np


class Detector:
    def predict(self, X, threshold):
        # A separate threshold for each detector, calibrated by the caller.
        return (self.score(X) > threshold).astype(np.int8)


def flat(X):
    return np.asarray(X).reshape(len(X), -1)
