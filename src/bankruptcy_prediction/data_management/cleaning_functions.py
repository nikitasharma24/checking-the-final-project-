from __future__ import annotations

from typing import Any

import pandas as pd

FINANCIAL_SIC_THRESHOLD: int = 6000
FYEAR_MIN: int = 2000
FYEAR_MAX: int = 2025

DATE_COLS: tuple[str, ...] = ("datadate", "dldte", "apdedate", "fdate")
STR_COLS: tuple[str, ...] = ("indfmt", "datafmt", "consol", "curcd", "costat")


def _missing_required_columns(df: pd.DataFrame, required: tuple[str, ...]) -> list[str]:
    """Return missing required columns."""
    return [col for col in required if col not in df.columns]


def _standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase and stripped strings."""
    df_out = df.copy()
    df_out.columns = [str(col).strip().lower() for col in df_out.columns]
    return df_out


def _normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes and string formats once."""
    df_out = df.copy()

    for col in DATE_COLS:
        if col in df_out.columns:
            df_out[col] = pd.to_datetime(df_out[col], errors="coerce")

    if "fyear" in df_out.columns:
        df_out["fyear"] = pd.to_numeric(df_out["fyear"], errors="coerce").astype(
            "Int64"
        )
    if "sic" in df_out.columns:
        df_out["sic"] = pd.to_numeric(df_out["sic"], errors="coerce").astype("Int64")
    if "at" in df_out.columns:
        df_out["at"] = pd.to_numeric(df_out["at"], errors="coerce").astype("Float64")

    for col in STR_COLS:
        if col in df_out.columns:
            df_out[col] = df_out[col].astype(str).str.strip().str.upper()

    return df_out


def _drop_missing_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows missing firm-year keys and fiscal date."""
    return df.dropna(subset=["gvkey", "fyear", "datadate"])


def _enforce_positive_assets(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows with positive total assets."""
    return df[df["at"].notna() & (df["at"] > 0)]


def _restrict_fyear_window(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict the sample to the locked fiscal-year window."""
    return df[df["fyear"].between(FYEAR_MIN, FYEAR_MAX)]


def _filter_costat(df: pd.DataFrame) -> pd.DataFrame:
    """Keep active and inactive firms only."""
    return df[df["costat"].isin(["A", "I"])]


def _filter_indfmt(df: pd.DataFrame) -> pd.DataFrame:
    """Keep industrial format observations only."""
    return df[df["indfmt"].eq("INDL")]


def _filter_datafmt(df: pd.DataFrame) -> pd.DataFrame:
    """Keep standardized format observations only."""
    return df[df["datafmt"].eq("STD")]


def _filter_consol(df: pd.DataFrame) -> pd.DataFrame:
    """Keep consolidated records only."""
    return df[df["consol"].eq("C")]


def _filter_currency(df: pd.DataFrame) -> pd.DataFrame:
    """Keep USD-denominated observations only."""
    return df[df["curcd"].eq("USD")]


def _exclude_financials(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude financial firms using the SIC threshold."""
    return df[df["sic"].notna() & (df["sic"] < FINANCIAL_SIC_THRESHOLD)]


def _deduplicate_firm_year(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate firm-years by keeping the latest datadate."""
    return (
        df.sort_values(["gvkey", "fyear", "datadate"])
        .drop_duplicates(subset=["gvkey", "fyear"], keep="last")
        .reset_index(drop=True)
    )


def clean_compustat(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean Compustat annual data using the project's locked sample rules.

    The cleaning step standardizes the schema, normalizes data types, removes
    unusable observations, applies the project's locked sample restrictions, and
    deduplicates firm-year observations by keeping the latest fiscal date within
    each `(gvkey, fyear)` pair.

    The enforced sample scope is:
        - industrial format only (`indfmt = INDL`)
        - standardized records only (`datafmt = STD`)
        - consolidated statements only (`consol = C`)
        - USD-denominated observations only (`curcd = USD`)
        - active and inactive firms only (`costat in {A, I}`)
        - non-financial firms only (`sic < 6000`)
        - fiscal years 2000 to 2025
        - positive total assets

    Missing values are not imputed at this stage. Downstream ratio construction
    and model estimation handle missingness explicitly.

    Args:
        df: Raw Compustat annual extract.

    Returns:
        A tuple `(df_out, report)` where `df_out` is the cleaned panel and
        `report` summarizes the number of observations remaining after each major
        cleaning step.
    """
    required = (
        "gvkey",
        "fyear",
        "datadate",
        "sic",
        "indfmt",
        "datafmt",
        "consol",
        "curcd",
        "costat",
        "at",
    )

    df_out = _standardize_column_names(df)

    missing = _missing_required_columns(df_out, required)
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    report: dict[str, Any] = {"n_rows_start": len(df_out)}

    df_out = _normalize_types(df_out)

    df_out = _drop_missing_keys(df_out)
    report["n_rows_after_drop_missing_keys"] = len(df_out)

    df_out = _enforce_positive_assets(df_out)
    report["n_rows_after_at_positive"] = len(df_out)

    df_out = _restrict_fyear_window(df_out)
    report["n_rows_after_fyear_window"] = len(df_out)

    df_out = _filter_costat(df_out)
    report["n_rows_after_costat_ai"] = len(df_out)

    df_out = _filter_indfmt(df_out)
    report["n_rows_after_indfmt_indl"] = len(df_out)

    df_out = _filter_datafmt(df_out)
    report["n_rows_after_datafmt_std"] = len(df_out)

    df_out = _filter_consol(df_out)
    report["n_rows_after_consol_c"] = len(df_out)

    df_out = _filter_currency(df_out)
    report["n_rows_after_curcd_usd"] = len(df_out)

    df_out = _exclude_financials(df_out)
    report["n_rows_after_exclude_financials"] = len(df_out)

    report["n_duplicate_gvkey_fyear_before"] = int(
        df_out.duplicated(subset=["gvkey", "fyear"]).sum()
    )

    df_out = _deduplicate_firm_year(df_out)

    report["n_rows_final"] = len(df_out)
    report["n_duplicate_gvkey_fyear_after"] = int(
        df_out.duplicated(subset=["gvkey", "fyear"]).sum()
    )
    report["n_firms"] = int(df_out["gvkey"].nunique())

    years = df_out["fyear"].dropna()
    if len(years) > 0:
        report["fyear_min"] = int(years.min())
        report["fyear_max"] = int(years.max())

    return df_out, report
