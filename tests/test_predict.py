import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from src.features import FeatureBuilder, build_features
from src.predict import DEFAULT_MODEL_PATH, DenialPredictor


REQUEST = {
    "loan_amount": 400_000, "property_value": 500_000, "income": 100_000,
    "dti_band": "43-49%", "loan_term": 360, "loan_type": "Conventional",
    "lien_status": "First", "construction_method": "Site-built", "total_units": 1,
}
FEATURES = list(build_features(REQUEST))


@pytest.fixture
def model_path(tmp_path):
    """A tiny model trained on random data, saved in the notebook's format."""
    rng = np.random.default_rng(42)
    rows = [{**REQUEST, "income": int(rng.integers(30_000, 300_000)),
             "dti_band": int(rng.integers(0, 7))} for _ in range(300)]
    X = pd.DataFrame([build_features(r) for r in rows])
    y = (X["dti_band"] + rng.normal(0, 1, len(X)) > 4).astype(int)
    pipeline = Pipeline([("model", LGBMClassifier(n_estimators=20, verbosity=-1))]).fit(X, y)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": pipeline, "explainer_pipeline": pipeline,
                 "threshold": 0.2, "feature_names": FEATURES}, path)
    return path


def test_prediction_matches_the_saved_model(model_path):
    result = DenialPredictor(model_path).predict(REQUEST)
    features = FeatureBuilder(FEATURES).build(REQUEST)
    expected = joblib.load(model_path)["model"].predict_proba(features)[0, 1]
    assert result["probability"] == pytest.approx(expected)
    assert result["above_threshold"] == (expected >= 0.2)


def test_contributions_are_named_and_sorted(model_path):
    contributions = DenialPredictor(model_path).predict(REQUEST, top_n=3)["contributions"]
    sizes = [abs(c["shap_value"]) for c in contributions]
    assert len(contributions) == 3
    assert sizes == sorted(sizes, reverse=True)
    assert contributions[0]["name"] == "Debt-to-income band"
    assert contributions[0]["value"] == "43-49%"


def test_model_is_loaded_only_once(model_path, monkeypatch):
    calls, real_load = [], joblib.load
    monkeypatch.setattr(joblib, "load", lambda path: calls.append(path) or real_load(path))
    predictor = DenialPredictor(model_path)
    predictor.predict(REQUEST)
    predictor.predict(REQUEST)
    assert len(calls) == 1


@pytest.mark.parametrize("change", [{"income": 0}, {"dti_band": 9}, {"loan_type": "Other"}])
def test_bad_input_is_rejected(model_path, change):
    with pytest.raises(ValueError):
        DenialPredictor(model_path).predict({**REQUEST, **change})


def test_hmda_style_dti_is_rejected(model_path):
    request = {k: v for k, v in REQUEST.items() if k != "dti_band"}
    with pytest.raises(ValueError, match="dti_band"):
        DenialPredictor(model_path).predict({**request, "debt_to_income_ratio": "45"})


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="no trained model")
def test_real_model_gives_a_probability():
    assert 0 <= DenialPredictor().predict(REQUEST)["probability"] <= 1
