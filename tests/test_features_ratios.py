import pandas as pd
import pytest

from src.features import add_ratio_columns, build_features


APP_ROW = {
    "loan_amount": 400_000, "property_value": 500_000, "income": 100_000,
    "dti_band": "36-42%", "loan_term": 360, "loan_type": "Conventional",
    "lien_status": "First", "construction_method": "Site-built", "total_units": 1,
}


def test_ratios_use_dollars_for_both_sides():
    result = add_ratio_columns(pd.DataFrame([build_features(APP_ROW)]))
    assert result.loc[0, "loan_to_income"] == pytest.approx(405_000 / 100_000)
    assert result.loc[0, "property_to_income"] == pytest.approx(505_000 / 100_000)


def test_input_frame_is_not_changed():
    frame = pd.DataFrame([build_features(APP_ROW)])
    before = frame.copy()
    add_ratio_columns(frame)
    pd.testing.assert_frame_equal(frame, before)
