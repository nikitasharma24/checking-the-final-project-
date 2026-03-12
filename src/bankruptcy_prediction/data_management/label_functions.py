from __future__ import annotations

from typing import Any

import pandas as pd

FAILURE_CODES: set[int] = {2, 3}
FAILURE_CODE_DESCRIPTIONS: dict[int, str] = {2: "Bankruptcy", 3: "Liquidation"}


def _to_datetime(sr: pd.Series) -> pd.Series:
    """Convert a Series to datetime with coercion."""
    return pd.to_datetime(sr, errors="coerce")


def _coerce_dlrsn_to_int(sr: pd.Series) -> pd.Series:
    """Convert dlrsn to nullable Int64."""
    return pd.to_numeric(sr, errors="coerce").astype("Int64")


def _build_label_report(
    *,
    window_days: int,
    df_out: pd.DataFrame,
    is_failure_code: pd.Series,
    failure: pd.Series,
    datadate: pd.Series,
    dldte: pd.Series,
) -> dict[str, Any]:
    """Build a metadata report for the failure label construction."""
    has_dates = datadate.notna() & dldte.notna()

    report: dict[str, Any] = {
        "window_days": int(window_days),
        "failure_codes": sorted(FAILURE_CODES),
        "failure_code_descriptions": FAILURE_CODE_DESCRIPTIONS,
        "n_rows": len(df_out),
        "n_failure_code_rows": int(is_failure_code.sum()),
        "n_failure_labeled": int(failure.sum(skipna=True)),
        "failure_rate": float(failure.mean(skipna=True)),
        "n_dldte_missing": int(dldte.isna().sum()),
        "n_datadate_missing": int(datadate.isna().sum()),
        "n_dldte_before_or_equal_datadate": int(
            (has_dates & (dldte <= datadate)).sum()
        ),
    }
    return report


def build_failure_label(
    df: pd.DataFrame,
    window_days: int = 365,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct the forward-looking failure label from deletion info.

    The dependent variable is defined using Compustat North America deletion
    fields:
        - DLRSN: Research Company Reason for Deletion
        - DLDTE: Research Company Deletion Date

    Locked failure definition:
        - Failure codes are DLRSN in {02, 03}, corresponding to Bankruptcy and
          Liquidation.
        - A firm-year (i, t) is labeled as failure if the deletion date occurs
          strictly after the fiscal year reporting date (datadate) and within
          the next `window_days` days.

    Formally:
        Failure(i, t+1) = 1 if:
            dlrsn ∈ {2, 3}
            AND dldte is not missing
            AND dldte > datadate
            AND dldte <= datadate + window_days
        else 0.

    Args:
        df: Validated Compustat firm-year panel.
        window_days: Forward-looking window length in days.

    Returns:
        (df_out, report) where df_out contains an Int64 `failure` column and
        report is a metadata dictionary summarizing label construction.
    """
    required = ("gvkey", "fyear", "datadate", "dlrsn", "dldte")
    missing = [c for c in required if c not in df.columns]
    if missing:
        msg = f"Missing required columns for failure label: {missing}"
        raise ValueError(msg)

    df_out = df.copy()

    datadate = _to_datetime(df_out["datadate"])
    dldte = _to_datetime(df_out["dldte"])
    dlrsn = _coerce_dlrsn_to_int(df_out["dlrsn"])

    is_failure_code = dlrsn.isin(FAILURE_CODES)
    has_dates = datadate.notna() & dldte.notna()
    is_future = has_dates & (dldte > datadate)
    within_window = is_future & (dldte <= (datadate + pd.Timedelta(days=window_days)))

    failure = (is_failure_code & within_window).astype("Int64")
    df_out["failure"] = failure.astype("Int64")

    report = _build_label_report(
        window_days=window_days,
        df_out=df_out,
        is_failure_code=is_failure_code,
        failure=failure,
        datadate=datadate,
        dldte=dldte,
    )

    return df_out, report
