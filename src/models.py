"""Custom model classes and the threshold rule.

These live in src/ (not the notebook) because joblib stores only a reference to
a class. Loading model.joblib later must be able to import it.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve

from src.features import RATIO_NAMES, add_ratio_columns


class RatioAdder(TransformerMixin, BaseEstimator):
    """Pipeline step that adds the ratio columns, so callers still pass ten features."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return add_ratio_columns(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([*self.feature_names_in_, *RATIO_NAMES], dtype=object)


class AveragingClassifier(ClassifierMixin, BaseEstimator):
    """Blend: the plain average of the members' predicted probabilities."""

    def __init__(self, estimators):
        self.estimators = estimators  # list of (name, unfitted estimator)

    def fit(self, X, y):
        self.estimators_ = [(name, clone(est).fit(X, y)) for name, est in self.estimators]
        self.classes_ = self.estimators_[0][1].classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        return np.mean([est.predict_proba(X) for _, est in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class DeterministicForest(RandomForestClassifier):
    """Random forest that trains in parallel but predicts on one thread.

    Parallel prediction can add the trees in a different order each time, which
    changes the last decimal places. One thread gives identical results.
    """

    def predict_proba(self, X):
        jobs, self.n_jobs = self.n_jobs, 1
        try:
            return super().predict_proba(X)
        finally:
            self.n_jobs = jobs


def pick_threshold(y_true, probability, min_recall=0.70):
    """Return the threshold with the highest precision while recall >= min_recall.

    A row is flagged as denied when probability >= threshold.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    # The last precision/recall point has no threshold, so drop it.
    allowed = np.where(recall[:-1] >= min_recall, precision[:-1], -1.0)
    # On a tie, take the highest threshold.
    best = np.flatnonzero(allowed == allowed.max())[-1]
    return float(thresholds[best])
