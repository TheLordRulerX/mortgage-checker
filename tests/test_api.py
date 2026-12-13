import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from api.main import DISCLAIMER, create_app
from src.features import build_features


REQUEST = {
    "loan_amount": 400_000, "property_value": 500_000, "income": 100_000,
    "dti_band": "43-49%", "loan_term": 360, "loan_type": "Conventional",
    "lien_status": "First", "construction_method": "Site-built", "total_units": 1,
}


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    """A tiny model and metadata file, so tests never need the real ones."""
    folder = tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(42)
    X = pd.DataFrame([build_features({**REQUEST, "dti_band": int(rng.integers(0, 7))})
                      for _ in range(300)])
    y = (X["dti_band"] + rng.normal(0, 1, len(X)) > 4).astype(int)
    pipeline = Pipeline([("model", LGBMClassifier(n_estimators=20, verbosity=-1))]).fit(X, y)
    model_path, metadata_path = folder / "model.joblib", folder / "metadata.json"
    joblib.dump({"model": pipeline, "explainer_pipeline": pipeline,
                 "threshold": 0.2, "feature_names": list(X.columns)}, model_path)
    metadata_path.write_text(json.dumps({"rows": 300, "denial_rate": 0.1}), encoding="utf-8")
    return model_path, metadata_path


@pytest.fixture
def client(paths):
    with TestClient(create_app(*paths)) as test_client:
        yield test_client


def test_health_and_metadata(client):
    assert client.get("/health").json() == {"status": "ok"}
    body = client.get("/metadata").json()
    assert body["rows"] == 300 and body["threshold"] == 0.2
    assert body["disclaimer"] == DISCLAIMER


def test_valid_request(client):
    response = client.post("/predict", json=REQUEST)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["above_threshold"] == (body["probability"] >= body["threshold"])
    assert len(body["contributions"]) == 5
    assert body["disclaimer"] == DISCLAIMER


@pytest.mark.parametrize("field, value", [
    ("income", 0), ("income", "100000"), ("loan_amount", -1), ("dti_band", "45"),
    ("loan_term", 0), ("loan_type", "Other"), ("total_units", 5), ("total_units", True),
])
def test_invalid_value(client, field, value):
    response = client.post("/predict", json={**REQUEST, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("field", list(REQUEST))
def test_missing_field(client, field):
    body = {key: value for key, value in REQUEST.items() if key != field}
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "missing"


def test_unknown_field(client):
    assert client.post("/predict", json={**REQUEST, "race": "x"}).status_code == 422


@pytest.mark.parametrize("number", ["NaN", "Infinity"])
def test_non_finite_number_is_a_422_not_a_crash(client, number):
    text = json.dumps(REQUEST).replace('"income": 100000', f'"income": {number}')
    response = client.post("/predict", content=text, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("content", [None, b"not a model"])
def test_model_that_cannot_load_gives_503(tmp_path, content):
    path = tmp_path / "model.joblib"   # missing, or present but broken
    if content:
        path.write_bytes(content)
    with TestClient(create_app(path, tmp_path / "metadata.json")) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/metadata").status_code == 503
        assert client.post("/predict", json=REQUEST).status_code == 503
