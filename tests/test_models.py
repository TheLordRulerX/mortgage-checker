import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models import AveragingClassifier, pick_threshold


def test_threshold_keeps_required_recall():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    threshold = pick_threshold(y, p, min_recall=0.70)
    assert threshold == 0.6
    assert ((p >= threshold) & (y == 1)).sum() / y.sum() >= 0.70


def test_blend_is_the_average_of_its_members():
    X = np.arange(20, dtype=float).reshape(-1, 1)
    y = (X[:, 0] > 9).astype(int)
    members = [("a", LogisticRegression(alpha=10.0)), ("b", LogisticRegression(alpha=0.1))]
    blend = AveragingClassifier(members).fit(X, y)
    expected = np.mean([m.predict_proba(X) for _, m in blend.estimators_], axis=0)
    np.testing.assert_allclose(blend.predict_proba(X), expected)
