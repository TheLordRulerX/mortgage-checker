import pytest

from src.features import DTI_BANDS, build_features


def raw_row(**overrides):
    row = {
        "loan_amount": 234999,
        "property_value": 414001,
        "income": 120,
        "debt_to_income_ratio": "36",
        "loan_term": 360,
        "loan_type": 2,
        "lien_status": 1,
        "construction_method": 1,
        "total_units": "1",
    }
    row.update(overrides)
    return row


def app_request(*, income=120000, dti_band=3, **overrides):
    request = {
        "loan_amount": 234999,
        "property_value": 414001,
        "income": income,
        "dti_band": dti_band,
        "loan_term": 360,
        "loan_type": "FHA",
        "lien_status": "First lien",
        "construction_method": "Site-built",
        "total_units": 1,
    }
    request.update(overrides)
    return request


@pytest.mark.parametrize(
    ("raw_dti", "expected_band"),
    [("36", 3), ("42", 3), ("43", 4), ("49", 4)],
)
def test_raw_and_app_inputs_produce_identical_features_at_dti_edges(
    raw_dti, expected_band
):
    raw = build_features(raw_row(debt_to_income_ratio=raw_dti))
    app = build_features(app_request(dti_band=expected_band))

    assert raw == app
    assert raw["dti_band"] == expected_band


@pytest.mark.parametrize(
    ("field", "amount", "expected_midpoint"),
    [
        (field, amount, midpoint)
        for field in ("loan_amount", "property_value")
        for amount, midpoint in [
            (9999, 5000),
            (10000, 15000),
            (19999, 15000),
            (20000, 25000),
        ]
    ],
)
def test_amounts_round_to_hmda_interval_midpoints(field, amount, expected_midpoint):
    features = build_features(raw_row(**{field: amount}))

    assert features[field] == expected_midpoint


def test_income_units_and_derived_ltv():
    features = build_features(raw_row())

    assert features["income"] == 120
    assert features["ltv"] == 235000 / 415000
    assert build_features(app_request()) == features


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("loan_amount", "", "loan_amount"),
        ("property_value", 0, "property_value"),
        ("income", float("nan"), "income"),
        ("debt_to_income_ratio", "Exempt", "debt_to_income_ratio"),
        ("debt_to_income_ratio", "42.5", "falls between"),
        ("debt_to_income_ratio", "-1", "zero or greater"),
        ("total_units", 5, "total_units"),
        ("loan_type", "Other", "loan_type"),
    ],
)
def test_invalid_raw_values_raise_clear_errors(field, value, message):
    with pytest.raises(ValueError, match=message):
        build_features(raw_row(**{field: value}))


def test_app_dti_band_accepts_selector_labels():
    assert build_features(app_request(dti_band=DTI_BANDS[4]))["dti_band"] == 4


def test_app_income_must_be_supplied_in_dollars():
    assert build_features(app_request(income=85000))["income"] == 85


def test_invalid_app_dti_band_raises_a_clear_error():
    with pytest.raises(ValueError, match="dti_band must be an integer from 0 to 6"):
        build_features(app_request(dti_band=7))


def test_missing_feature_raises_a_clear_error():
    row = raw_row()
    del row["loan_term"]

    with pytest.raises(ValueError, match="Missing required input: loan_term"):
        build_features(row)
