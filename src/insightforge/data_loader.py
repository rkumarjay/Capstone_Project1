"""Step 1 - Data preparation.

The brief states the data is pre-prepared, so this module validates rather than
cleans, then derives the grouping columns every downstream analysis needs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import SALES_DATA_PATH

REQUIRED_COLUMNS = [
    "Date",
    "Product",
    "Region",
    "Sales",
    "Customer_Age",
    "Customer_Gender",
    "Customer_Satisfaction",
]

AGE_BINS = [17, 24, 34, 44, 54, 200]
AGE_LABELS = ["18-24", "25-34", "35-44", "45-54", "55+"]

SATISFACTION_BINS = [0, 2.5, 3.5, 5.0]
SATISFACTION_LABELS = ["Low (<2.5)", "Medium (2.5-3.5)", "High (>3.5)"]


class DataValidationError(ValueError):
    """Raised when the source file does not match the expected schema."""


def load_sales_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the sales CSV, validate its schema, and add derived columns."""
    path = Path(path) if path is not None else SALES_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Sales data not found at {path}. Copy sales_data.csv into data/."
        )

    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required column(s): {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise DataValidationError("One or more Date values could not be parsed.")

    for col in ("Sales", "Customer_Age", "Customer_Satisfaction"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            raise DataValidationError(f"Column {col} contains non-numeric values.")

    return _add_derived_columns(df).sort_values("Date").reset_index(drop=True)


def _add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Year"] = df["Date"].dt.year
    df["Quarter"] = df["Date"].dt.year.astype(str) + "-Q" + df["Date"].dt.quarter.astype(str)
    df["YearMonth"] = df["Date"].dt.strftime("%Y-%m")
    df["MonthName"] = df["Date"].dt.strftime("%B")
    df["DayOfWeek"] = df["Date"].dt.day_name()

    df["AgeGroup"] = pd.cut(
        df["Customer_Age"], bins=AGE_BINS, labels=AGE_LABELS, right=True
    ).astype(str)
    df["SatisfactionBand"] = pd.cut(
        df["Customer_Satisfaction"],
        bins=SATISFACTION_BINS,
        labels=SATISFACTION_LABELS,
        right=True,
        include_lowest=True,
    ).astype(str)
    df["Segment"] = df["AgeGroup"] + " " + df["Customer_Gender"]
    return df


def dataset_profile(df: pd.DataFrame) -> dict:
    """A compact description of the dataset, used in reports and the UI."""
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "date_min": df["Date"].min().date().isoformat(),
        "date_max": df["Date"].max().date().isoformat(),
        "products": sorted(df["Product"].unique().tolist()),
        "regions": sorted(df["Region"].unique().tolist()),
        "genders": sorted(df["Customer_Gender"].unique().tolist()),
        "age_groups": AGE_LABELS,
        "missing_values": int(df[REQUIRED_COLUMNS].isna().sum().sum()),
    }
