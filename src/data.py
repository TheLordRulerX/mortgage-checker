"""Load and filter the 2022 New Jersey HMDA data."""

import os
from pathlib import Path

import pandas as pd


DATA_FILENAME = "HMDA 2022 New Jersey.csv"
NUMERIC_FIELDS = {
    "action_taken",
    "loan_purpose",
    "occupancy_type",
    "open-end_line_of_credit",
    "business_or_commercial_purpose",
    "reverse_mortgage",
    "loan_amount",
    "property_value",
    "loan_term",
    "income",
}
TEXT_FIELDS = {
    "lei",
    "derived_msa-md",
    "state_code",
    "county_code",
    "census_tract",
    "conforming_loan_limit",
    "derived_loan_product_type",
    "derived_dwelling_category",
    "derived_ethnicity",
    "derived_race",
    "derived_sex",
    "total_units",
    "debt_to_income_ratio",
    "applicant_age",
    "co-applicant_age",
}
REQUIRED_INPUTS = (
    "debt_to_income_ratio",
    "income",
    "property_value",
    "loan_term",
    "loan_amount",
)


def get_data_path(path: str | Path | None = None) -> Path:
    """Return the explicit path, DATA_PATH, or the default project CSV path."""
    project_root = Path(__file__).resolve().parents[1]
    selected_path = path or os.getenv("DATA_PATH")
    if selected_path is None:
        return project_root / "data" / DATA_FILENAME

    selected_path = Path(selected_path).expanduser()
    if not selected_path.is_absolute():
        selected_path = project_root / selected_path
    return selected_path


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Read the CSV, preserving HMDA DTI and unit values as text."""
    csv_path = get_data_path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"HMDA CSV not found at {csv_path}. Set DATA_PATH or place the file "
            f"at data/{DATA_FILENAME}."
        )

    return pd.read_csv(
        csv_path,
        dtype={"total_units": "string", "debt_to_income_ratio": "string"},
        low_memory=False,
    )


def _coerce_numeric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric fields safely, turning invalid values into missing data."""
    result = frame.copy()
    for column in TEXT_FIELDS.intersection(result.columns):
        result[column] = result[column].astype("string")
    numeric_columns = result.columns.difference(TEXT_FIELDS)
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def _report(stage: str, frame: pd.DataFrame) -> None:
    """Print the remaining row count and denial rate at a filtering stage."""
    if frame.empty:
        rate = "n/a"
    else:
        denied_rate = frame["action_taken"].eq(3).mean() * 100
        rate = f"{denied_rate:.1f}%"
    print(f"After {stage}: {len(frame):,} rows; denial rate {rate}")


def filter_data(frame: pd.DataFrame, *, verbose: bool = True) -> pd.DataFrame:
    """Apply the FULL_PLAN.md filters and add the binary `denied` target."""
    data = _coerce_numeric_columns(frame)

    filters = (
        ("decisions (action_taken 1, 2, 3)", data["action_taken"].isin([1, 2, 3])),
        ("purchase (loan_purpose 1)", data["loan_purpose"].eq(1)),
        ("owner-occupied (occupancy_type 1)", data["occupancy_type"].eq(1)),
    )
    for name, keep in filters:
        data = data.loc[keep].copy()
        if verbose:
            _report(name, data)

    ordinary_loan = (
        data["open-end_line_of_credit"].eq(2)
        & data["business_or_commercial_purpose"].eq(2)
        & data["reverse_mortgage"].eq(2)
    )
    data = data.loc[ordinary_loan].copy()
    if verbose:
        _report("ordinary loans", data)

    data = data.loc[data["total_units"].isin(["1", "2", "3", "4"])].copy()
    if verbose:
        _report("1-4 total units", data)

    present = pd.Series(True, index=data.index)
    for column in REQUIRED_INPUTS:
        values = data[column]
        present &= values.notna()
        if column == "debt_to_income_ratio":
            present &= values.str.strip().ne("")
    data = data.loc[present].copy()
    if verbose:
        _report("required inputs present", data)

    data = data.loc[data["income"].gt(0)].copy()
    if verbose:
        _report("income greater than zero", data)

    data["denied"] = data["action_taken"].eq(3).astype("int8")
    return data


def load_and_filter_data(
    path: str | Path | None = None, *, verbose: bool = True
) -> pd.DataFrame:
    """Load the configured CSV and return its filtered modeling rows."""
    return filter_data(load_data(path), verbose=verbose)
