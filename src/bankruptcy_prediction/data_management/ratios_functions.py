from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _to_float(sr: pd.Series) -> pd.Series:
    """Coerce a Series to pandas Float64 with invalid values set to NA."""
    return pd.to_numeric(sr, errors="coerce").astype("Float64")


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Safely divide two series; denominator must be > 0, else NA."""
    denom_ok = denominator.notna() & (denominator > 0)

    out = pd.Series(pd.NA, index=numerator.index, dtype="Float64")
    out.loc[denom_ok] = (numerator.loc[denom_ok] / denominator.loc[denom_ok]).astype(
        "Float64"
    )
    return out


def compute_market_equity(df: pd.DataFrame) -> pd.Series:
    """Compute market equity using mkvalt else csho * prcc_f."""
    if "mkvalt" in df.columns:
        mkvalt = _to_float(df["mkvalt"])
    else:
        mkvalt = pd.Series(pd.NA, index=df.index, dtype="Float64")

    if {"csho", "prcc_f"}.issubset(df.columns):
        csho = _to_float(df["csho"])
        prcc_f = _to_float(df["prcc_f"])
        fallback = (csho * prcc_f).astype("Float64")
    else:
        fallback = pd.Series(pd.NA, index=df.index, dtype="Float64")

    out = mkvalt.copy()
    out = out.where(out.notna(), fallback)
    return out.astype("Float64")


def _add_base_ratios(
    df_out: pd.DataFrame,
    at: pd.Series,
    lt: pd.Series,
    act: pd.Series,
    lct: pd.Series,
    re: pd.Series,
    ebit: pd.Series,
    sale: pd.Series,
    ni: pd.Series,
) -> None:
    """Add shared ratios used across Altman/Zmijewski/Ohlson features."""
    wc = (act - lct).astype("Float64")

    df_out["wc_ta"] = safe_divide(wc, at)
    df_out["re_ta"] = safe_divide(re, at)
    df_out["ebit_ta"] = safe_divide(ebit, at)
    df_out["sale_ta"] = safe_divide(sale, at)

    df_out["tl_ta"] = safe_divide(lt, at)
    df_out["ca_cl"] = safe_divide(act, lct)
    df_out["roa"] = safe_divide(ni, at)

    mve = compute_market_equity(df_out)
    df_out["mve"] = mve
    df_out["mve_tl"] = safe_divide(mve, lt)


def _add_ohlson_features(
    df_out: pd.DataFrame,
    at: pd.Series,
    lt: pd.Series,
    act: pd.Series,
    lct: pd.Series,
) -> None:
    """Add Ohlson-style features used by the O-score specification."""
    df_out["size"] = pd.Series(pd.NA, index=df_out.index, dtype="Float64")
    at_ok = at.notna() & (at > 0)
    df_out.loc[at_ok, "size"] = np.log(at.loc[at_ok].astype("float64"))
    df_out["size"] = df_out["size"].astype("Float64")

    df_out["cl_ca"] = safe_divide(lct, act)

    df_out["oeneg"] = (lt > at).astype("Float64")

    if "oancf" in df_out.columns:
        oancf = _to_float(df_out["oancf"])
        df_out["futl"] = safe_divide(oancf, lt)
    else:
        df_out["futl"] = pd.Series(pd.NA, index=df_out.index, dtype="Float64")

    df_sorted = df_out.sort_values(["gvkey", "fyear"])
    ni = _to_float(df_sorted["ni"])
    ni_lag = df_sorted.groupby("gvkey", sort=False)["ni"].shift(1)

    df_sorted["intwo"] = ((ni < 0) & (_to_float(ni_lag) < 0)).astype("Float64")

    denom = (ni.abs() + _to_float(ni_lag).abs()).astype("Float64")
    df_sorted["chin"] = safe_divide((ni - _to_float(ni_lag)).astype("Float64"), denom)

    df_out["intwo"] = df_sorted["intwo"].reindex(df_out.index)
    df_out["chin"] = df_sorted["chin"].reindex(df_out.index)


def _build_coverage_report(
    df_out: pd.DataFrame, feature_cols: list[str]
) -> dict[str, Any]:
    """Build a missingness report for a list of feature columns."""
    coverage: dict[str, Any] = {}
    for col in feature_cols:
        coverage[col] = {
            "n_missing": int(df_out[col].isna().sum()),
            "share_missing": float(df_out[col].isna().mean()),
        }
    return coverage


def compute_ratios(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute accounting ratios and Ohlson-style features used across models.

    This function constructs the core ratio inputs used by the project models.
    It does not drop observations. Ratios that are undefined due to missing
    inputs or non-positive denominators are set to NA.

    Args:
        df: Firm-year panel with required Compustat columns.

    Returns:
        (df_out, report) where df_out is the input data with added feature columns,
        and report contains coverage statistics and metadata.
    """
    required = (
        "gvkey",
        "fyear",
        "at",
        "lt",
        "act",
        "lct",
        "re",
        "ebit",
        "sale",
        "ni",
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        msg = f"Missing required columns for ratios/features: {missing}"
        raise ValueError(msg)

    df_out = df.copy()

    at = _to_float(df_out["at"])
    lt = _to_float(df_out["lt"])
    act = _to_float(df_out["act"])
    lct = _to_float(df_out["lct"])
    re = _to_float(df_out["re"])
    ebit = _to_float(df_out["ebit"])
    sale = _to_float(df_out["sale"])
    ni = _to_float(df_out["ni"])

    _add_base_ratios(
        df_out=df_out,
        at=at,
        lt=lt,
        act=act,
        lct=lct,
        re=re,
        ebit=ebit,
        sale=sale,
        ni=ni,
    )
    _add_ohlson_features(
        df_out=df_out,
        at=at,
        lt=lt,
        act=act,
        lct=lct,
    )

    feature_cols = [
        "wc_ta",
        "re_ta",
        "ebit_ta",
        "sale_ta",
        "tl_ta",
        "ca_cl",
        "roa",
        "mve",
        "mve_tl",
        "size",
        "cl_ca",
        "oeneg",
        "futl",
        "intwo",
        "chin",
    ]

    report: dict[str, Any] = {
        "n_rows": len(df_out),
        "feature_columns": feature_cols,
        "feature_coverage": _build_coverage_report(df_out, feature_cols),
        "safe_division_rule": "denominator must be > 0; otherwise NA",
    }

    return df_out, report
