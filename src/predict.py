"""Load the saved model once and explain single predictions."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from src.features import DTI_BANDS, FeatureBuilder


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"

PLAIN_NAMES = {
    "loan_amount": "Loan amount",
    "property_value": "Property value",
    "ltv": "Loan-to-value ratio",
    "income": "Yearly income",
    "dti_band": "Debt-to-income band",
    "loan_term": "Loan term",
    "loan_type": "Loan type",
    "lien_status": "Lien position",
    "construction_method": "Construction method",
    "total_units": "Number of units",
    "loan_to_income": "Loan-to-income ratio",
    "property_to_income": "Property value-to-income ratio",
}
CODE_LABELS = {
    "loan_type": {1: "Conventional", 2: "FHA", 3: "VA", 4: "USDA"},
    "lien_status": {1: "First lien", 2: "Second lien"},
    "construction_method": {1: "Site-built", 2: "Manufactured"},
}


def _display_value(name: str, value: float) -> str:
    """Format a model feature value for a person to read."""
    if name in CODE_LABELS:
        return CODE_LABELS[name][int(value)]
    if name == "dti_band":
        return DTI_BANDS[int(value)]
    if name in ("loan_amount", "property_value"):
        return f"${value:,.0f}"
    if name == "income":
        return f"${value * 1_000:,.0f}"  # the model stores thousands
    if name == "ltv":
        return f"{value:.0%}"
    if name == "loan_term":
        return f"{value:.0f} months"
    if name == "total_units":
        return f"{value:.0f}"
    return f"{value:.2f}"


class DenialPredictor:
    """Estimate the chance of denial for one planned home purchase.

    Create ONE instance and reuse it: the model is loaded in __init__.
    Only load model files you made, because loading a joblib file can run code.
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        bundle = joblib.load(model_path)
        self._model = bundle["model"]
        self.threshold = float(bundle["threshold"])
        self._builder = FeatureBuilder(bundle["feature_names"])

        pipeline = bundle["explainer_pipeline"]  # uncalibrated
        self._steps = pipeline[:-1] if len(pipeline) > 1 else None
        # TreeExplainer supports the tree models only and raises for others.
        self._explainer = shap.TreeExplainer(pipeline[-1])

    def predict(self, request: Mapping[str, Any], top_n: int = 5) -> dict[str, Any]:
        """Return the probability, the threshold flag and the largest SHAP values.

        `request` uses app units (income in dollars) and a `dti_band`.
        Invalid input raises ValueError.
        """
        features = self._builder.build(request)
        probability = float(self._model.predict_proba(features)[0, 1])
        return {
            "probability": probability,
            "above_threshold": probability >= self.threshold,
            "threshold": self.threshold,
            "contributions": self._explain(features)[:top_n],
        }

    def _explain(self, features) -> list[dict[str, Any]]:
        """SHAP values in log-odds for one row, largest effect first."""
        row = self._steps.transform(features) if self._steps is not None else features
        values = np.asarray(self._explainer(row).values)[0]
        if values.ndim == 2:  # random forest: one column per class
            values = values[:, 1]

        contributions = [
            {
                "feature": name,
                "name": PLAIN_NAMES.get(name, name),
                "value": _display_value(name, float(row[name].iloc[0])),
                "shap_value": float(shap_value),
                "direction": "raises" if shap_value > 0 else "lowers" if shap_value < 0 else "no effect",
            }
            for name, shap_value in zip(row.columns, values)
        ]
        return sorted(contributions, key=lambda c: abs(c["shap_value"]), reverse=True)
