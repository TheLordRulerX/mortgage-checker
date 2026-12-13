import pandas as pd
import pytest

from src.data import filter_data, load_data


def make_row(**overrides):
    row = {
        "action_taken": "1",
        "loan_purpose": "1",
        "occupancy_type": "1",
        "open-end_line_of_credit": "2",
        "business_or_commercial_purpose": "2",
        "reverse_mortgage": "2",
        "total_units": "1",
        "debt_to_income_ratio": "30%-<36%",
        "income": "120",
        "property_value": "250000",
        "loan_term": "360",
        "loan_amount": "200000",
    }
    row.update(overrides)
    return row


@pytest.fixture
def sample_rows():
    return pd.DataFrame(
        [
            make_row(action_taken="3"),
            make_row(action_taken="2"),
            make_row(action_taken="4"),
            make_row(loan_purpose="5"),
            make_row(occupancy_type="2"),
            make_row(**{"open-end_line_of_credit": "1"}),
            make_row(business_or_commercial_purpose="1"),
            make_row(reverse_mortgage="1"),
            make_row(total_units="5"),
            make_row(debt_to_income_ratio=None),
            make_row(income="not-a-number"),
            make_row(property_value="NA"),
            make_row(loan_term="unknown"),
            make_row(loan_amount="unknown"),
            make_row(income="0"),
            make_row(income="-1"),
        ]
    )


def test_filter_data_applies_rules_and_creates_denied(sample_rows):
    result = filter_data(sample_rows, verbose=False)

    assert result["action_taken"].tolist() == [3, 2]
    assert result["denied"].tolist() == [1, 0]
    assert result["total_units"].tolist() == ["1", "1"]
    assert result["debt_to_income_ratio"].tolist() == [
        "30%-<36%",
        "30%-<36%",
    ]


def test_load_data_uses_text_types_and_coerces_numeric_safely(tmp_path):
    csv_path = tmp_path / "small.csv"
    pd.DataFrame(
        [make_row(total_units="2", income="bad")]
    ).to_csv(csv_path, index=False)

    loaded = load_data(csv_path)
    filtered = filter_data(loaded, verbose=False)

    assert loaded["total_units"].dtype.name == "string"
    assert loaded["debt_to_income_ratio"].dtype.name == "string"
    assert filtered.empty


def test_load_data_uses_data_path_environment_variable(tmp_path, monkeypatch):
    csv_path = tmp_path / "configured.csv"
    pd.DataFrame([make_row()]).to_csv(csv_path, index=False)
    monkeypatch.setenv("DATA_PATH", str(csv_path))

    loaded = load_data()

    assert len(loaded) == 1
    assert loaded.loc[0, "total_units"] == "1"
