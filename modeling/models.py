"""Small helper classes. Kept in their own module so saved models load anywhere
with "import modeling.models" (do not move these into train.py)."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class ClippedRegressor(BaseEstimator, RegressorMixin):
    """Wraps a regressor and clips its predictions to the rating range 1-5."""

    def __init__(self, estimator, low=1.0, high=5.0):
        self.estimator = estimator
        self.low = low
        self.high = high

    def __sklearn_is_fitted__(self):
        return True  # the wrapped estimator is already fitted when it is wrapped

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.estimator.predict(X), self.low, self.high)