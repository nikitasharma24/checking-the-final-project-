from __future__ import annotations

from typing import Any

import pandas as pd

from bankruptcy_prediction.config import (
    REQUIRED_BASE_COLUMNS,
    REQUIRED_FOR_ALTMAN,
    REQUIRED_FOR_LABEL,
    REQUIRED_FOR_OHLSON_CORE,
    REQUIRED_FOR_ZMIJEWSKI,
    VALIDATION_DIAGNOSTIC_COLS,
)


def _missing_columns(df: pd.DataFrame, required: tuple[str, ...]) -> list[str]:
    """Return missing columns from a required set."""
    return [col for col in required if col not in df.columns]


def _count_missing(df: pd.DataFrame, col: str) -> int:
    """Count missing values for a column."""
    return int(df[col].isna().sum())


def _count_nonpositive(df: pd.DataFrame, col: str) -> int:
    """Count values <= 0 for a numeric column."""
    return int((df[col].notna() & (df[col] <= 0)).sum())


def _safe_datetime_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Return datetime series if column exists else empty datetime series."""
    if col not in df.columns:
        return pd.to_datetime(pd.Series([], dtype="datetime64[ns]"))
    return pd.to_datetime(df[col], errors="coerce", format="mixed")


def validate_compustat(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate cleaned Compustat data for downstream ratio and label construction.

    This function performs non-destructive validation checks on the cleaned panel.
    It does not alter rows or values. Instead, it verifies invariants and produces
    a structured report for debugging and documentation.

    Checks include:
        - Presence of required columns for the project pipeline.
        - Uniqueness of the panel key (gvkey, fyear).
        - Missingness and denominator-risk diagnostics for key accounting fields.
        - Date parsing and date-order diagnostics for deletion dates.

    Args:
        df: Cleaned Compustat DataFrame.

    Returns:
        The unmodified input DataFrame and a validation report dictionary.
    """
    report: dict[str, Any] = {"n_rows": len(df), "n_cols": int(df.shape[1])}

    missing_base = _missing_columns(df, REQUIRED_BASE_COLUMNS)
    if missing_base:
        msg = f"Missing required base columns: {missing_base}"
        raise ValueError(msg)

    duplicate_key_count = int(df.duplicated(subset=["gvkey", "fyear"]).sum())
    report["n_duplicate_gvkey_fyear"] = duplicate_key_count
    if duplicate_key_count > 0:
        msg = "Found duplicate (gvkey, fyear) rows in cleaned dataset."
        raise ValueError(msg)

    report["fyear_min"] = int(df["fyear"].min())
    report["fyear_max"] = int(df["fyear"].max())
    report["n_firms"] = int(df["gvkey"].nunique())

    column_groups: dict[str, tuple[str, ...]] = {
        "label": REQUIRED_FOR_LABEL,
        "altman_inputs": REQUIRED_FOR_ALTMAN,
        "zmijewski_inputs": REQUIRED_FOR_ZMIJEWSKI,
        "ohlson_core_inputs": REQUIRED_FOR_OHLSON_CORE,
    }
    report["missing_columns_by_group"] = {
        group: _missing_columns(df, cols) for group, cols in column_groups.items()
    }

    missingness: dict[str, int] = {}
    nonpositive: dict[str, int] = {}
    for col in VALIDATION_DIAGNOSTIC_COLS:
        if col in df.columns:
            missingness[col] = _count_missing(df, col)
            nonpositive[col] = _count_nonpositive(df, col)

    report["missingness_counts"] = missingness
    report["nonpositive_counts"] = nonpositive

    has_dldte = "dldte" in df.columns
    datadate = _safe_datetime_series(df, "datadate")
    dldte = _safe_datetime_series(df, "dldte")

    report["n_missing_datadate_after_parse"] = int(datadate.isna().sum())
    if has_dldte:
        report["n_missing_dldte_after_parse"] = int(dldte.isna().sum())

        has_both = datadate.notna() & dldte.notna()
        report["n_dldte_before_datadate"] = int((has_both & (dldte < datadate)).sum())

    if "dlrsn" in df.columns:
        dlrsn_counts = df["dlrsn"].dropna().value_counts().head(30)
        report["dlrsn_top_values"] = {
            str(key): int(value) for key, value in dlrsn_counts.items()
        }

    return df, report
