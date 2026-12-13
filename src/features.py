"""Build the shared model features from HMDA rows or app requests."""

from collections.abc import Mapping
import math
from typing import Any

import pandas as pd


DTI_BANDS = (
    "<20%",
    "20%-<30%",
    "30%-<36%",
    "36-42%",
    "43-49%",
    "50%-60%",
    ">60%",
)

_LOAN_TYPES = {
    "conventional": 1,
    "fha": 2,
    "va": 3,
    "usda": 4,
}
_LIEN_STATUSES = {
    "first": 1,
    "first lien": 1,
    "second": 2,
    "second lien": 2,
    "subordinate lien": 2,
}
_CONSTRUCTION_METHODS = {
    "site-built": 1,
    "site built": 1,
    "manufactured": 2,
    "manufactured home": 2,
}


def _number(name: str, value: Any, *, positive: bool = False) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number; got {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {value!r}")
    if positive and number <= 0:
        raise ValueError(f"{name} must be greater than zero; got {value!r}")
    return number


def _required(row: Mapping[str, Any], name: str) -> Any:
    if name not in row:
        raise ValueError(f"Missing required input: {name}")
    return row[name]


def _category(name: str, value: Any, labels: Mapping[str, int], maximum: int) -> int:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in labels:
            return labels[normalized]
        value = normalized

    number = _number(name, value)
    if not number.is_integer() or not 1 <= number <= maximum:
        allowed = ", ".join(str(code) for code in range(1, maximum + 1))
        raise ValueError(f"{name} must be one of {allowed} or a supported label")
    return int(number)


def _dti_band(value: Any, *, from_hmda: bool) -> int:
    if isinstance(value, str):
        normalized = value.strip()
        if normalized in DTI_BANDS:
            return DTI_BANDS.index(normalized)
        if not from_hmda:
            raise ValueError(
                "dti_band must be an integer from 0 to 6 or one of DTI_BANDS"
            )
        normalized = normalized.removesuffix("%").strip()
        if normalized.startswith("> "):
            normalized = ">" + normalized[2:]
        if normalized in {"<20", "20%-<30", "30%-<36", "50%-60", ">60"}:
            return {
                "<20": 0,
                "20%-<30": 1,
                "30%-<36": 2,
                "50%-60": 5,
                ">60": 6,
            }[normalized]
        value = normalized

    if not from_hmda:
        number = _number("dti_band", value)
        if number.is_integer() and 0 <= number <= 6:
            return int(number)
        raise ValueError("dti_band must be an integer from 0 to 6")

    ratio = _number("debt_to_income_ratio", value)
    if ratio < 0:
        raise ValueError("debt_to_income_ratio must be zero or greater")
    if ratio < 20:
        return 0
    if ratio < 30:
        return 1
    if ratio < 36:
        return 2
    if 36 <= ratio <= 42:
        return 3
    if 43 <= ratio <= 49:
        return 4
    if 50 <= ratio <= 60:
        return 5
    if ratio > 60:
        return 6
    raise ValueError(
        f"debt_to_income_ratio {value!r} falls between the defined HMDA DTI bands"
    )


def build_features(row: Mapping[str, Any]) -> dict[str, int | float]:
    """Convert one raw HMDA row or app request into the ten model features.

    HMDA income is already in thousands of dollars. App income is supplied in
    dollars and is divided by 1,000 so both input paths produce the same value.
    """
    if not isinstance(row, Mapping):
        if hasattr(row, "to_dict"):
            row = row.to_dict()
        else:
            raise TypeError("row must be a mapping or a pandas Series")

    has_hmda_dti = "debt_to_income_ratio" in row
    has_app_dti = "dti_band" in row
    if has_hmda_dti == has_app_dti:
        raise ValueError("Provide exactly one of debt_to_income_ratio or dti_band")

    loan_amount = _number("loan_amount", _required(row, "loan_amount"), positive=True)
    property_value = _number(
        "property_value", _required(row, "property_value"), positive=True
    )
    rounded_loan = math.floor(loan_amount / 10_000) * 10_000 + 5_000
    rounded_property = math.floor(property_value / 10_000) * 10_000 + 5_000

    income = _number("income", _required(row, "income"), positive=True)
    if has_app_dti:
        income /= 1_000

    dti_value = row["debt_to_income_ratio"] if has_hmda_dti else row["dti_band"]
    dti_band = _dti_band(dti_value, from_hmda=has_hmda_dti)

    loan_term = _number("loan_term", _required(row, "loan_term"), positive=True)
    total_units_value = _number(
        "total_units", _required(row, "total_units"), positive=True
    )
    if not total_units_value.is_integer() or not 1 <= total_units_value <= 4:
        raise ValueError("total_units must be a whole number from 1 to 4")

    return {
        "loan_amount": rounded_loan,
        "property_value": rounded_property,
        "ltv": rounded_loan / rounded_property,
        "income": income,
        "dti_band": dti_band,
        "loan_term": loan_term,
        "loan_type": _category(
            "loan_type", _required(row, "loan_type"), _LOAN_TYPES, 4
        ),
        "lien_status": _category(
            "lien_status", _required(row, "lien_status"), _LIEN_STATUSES, 2
        ),
        "construction_method": _category(
            "construction_method",
            _required(row, "construction_method"),
            _CONSTRUCTION_METHODS,
            2,
        ),
        "total_units": int(total_units_value),
    }


RATIO_NAMES = ("loan_to_income", "property_to_income")


def add_ratio_columns(frame):
    """Return a copy of a model-feature DataFrame with the two ratio columns.

    The input must come from build_features, so income is in THOUSANDS of
    dollars while loan_amount and property_value are in dollars.
    """
    income_dollars = frame["income"] * 1_000
    return frame.assign(
        loan_to_income=frame["loan_amount"] / income_dollars,
        property_to_income=frame["property_value"] / income_dollars,
    )


class FeatureBuilder:
    """Turn one app request into a one-row model input with a fixed column order."""

    def __init__(self, feature_names):
        self.feature_names = list(feature_names)

    def build(self, request: Mapping[str, Any]) -> pd.DataFrame:
        # HMDA-style DTI would make build_features read income as thousands.
        if "dti_band" not in request:
            raise ValueError("Missing required input: dti_band")
        return pd.DataFrame([build_features(request)])[self.feature_names]
