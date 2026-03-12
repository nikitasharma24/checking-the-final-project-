from __future__ import annotations

from typing import Any

import pandas as pd

from bankruptcy_prediction import config


def _to_float(sr: pd.Series) -> pd.Series:
    """Coerce a Series to pandas Float64 with invalid values set to NA."""
    return pd.to_numeric(sr, errors="coerce").astype("Float64")


def _missing_required_columns(df: pd.DataFrame) -> list[str]:
    """Return missing required Altman input columns."""
    return [col for col in config.ALTMAN_FEATURES if col not in df.columns]


def _winsorize(sr: pd.Series, lower_q: float, upper_q: float) -> pd.Series:
    """Winsorize a numeric series at given quantiles."""
    x = _to_float(sr)
    lo = x.quantile(lower_q)
    hi = x.quantile(upper_q)
    return x.clip(lower=lo, upper=hi).astype("Float64")


def _compute_z(
    wc_ta: pd.Series,
    re_ta: pd.Series,
    ebit_ta: pd.Series,
    mve_tl: pd.Series,
    sale_ta: pd.Series,
) -> pd.Series:
    """Compute the Altman (1968) Z-score."""
    z = (
        1.2 * _to_float(wc_ta)
        + 1.4 * _to_float(re_ta)
        + 3.3 * _to_float(ebit_ta)
        + 0.6 * _to_float(mve_tl)
        + 1.0 * _to_float(sale_ta)
    )
    return z.astype("Float64")


def add_altman_scores(
    df: pd.DataFrame,
    *,
    winsor_lower_q: float = 0.01,
    winsor_upper_q: float = 0.99,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add Altman Z-score and a monotone risk transform to a model-base panel.

    Implements the Altman (1968) score:

        Z = 1.2 * WC/TA + 1.4 * RE/TA + 3.3 * EBIT/TA + 0.6 * MVE/TL
            + 1.0 * Sales/TA

    The function winsorizes the five ratio inputs, computes the score, and adds
    both `altman_z` and `altman_risk` to the returned DataFrame. The risk
    variable is defined as the negative of the Z-score so that higher values
    correspond to higher bankruptcy risk.

    Args:
        df: Firm-year panel containing the required Altman ratio inputs.
        winsor_lower_q: Lower winsorization quantile.
        winsor_upper_q: Upper winsorization quantile.

    Returns:
        A tuple `(df_out, report)` where `df_out` is a copy of the input with
        `altman_z` and `altman_risk` added, and `report` summarizes row count,
        missing-score coverage, winsorization settings, and input/output fields.
    """
    missing = _missing_required_columns(df)
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    df_out = df.copy()

    wc = _winsorize(df_out["wc_ta"], winsor_lower_q, winsor_upper_q)
    re = _winsorize(df_out["re_ta"], winsor_lower_q, winsor_upper_q)
    ebit = _winsorize(df_out["ebit_ta"], winsor_lower_q, winsor_upper_q)
    mve = _winsorize(df_out["mve_tl"], winsor_lower_q, winsor_upper_q)
    sale = _winsorize(df_out["sale_ta"], winsor_lower_q, winsor_upper_q)

    z = _compute_z(wc, re, ebit, mve, sale)

    df_out[config.ALTMAN_OUTPUT_COLS[0]] = z
    df_out[config.ALTMAN_OUTPUT_COLS[1]] = (-z).astype("Float64")

    report: dict[str, Any] = {
        "n_rows": len(df_out),
        "n_missing_altman_z": int(df_out[config.ALTMAN_OUTPUT_COLS[0]].isna().sum()),
        "share_missing_altman_z": float(
            df_out[config.ALTMAN_OUTPUT_COLS[0]].isna().mean()
        ),
        "winsorization": {
            "lower": float(winsor_lower_q),
            "upper": float(winsor_upper_q),
        },
        "inputs": list(config.ALTMAN_FEATURES),
        "outputs": list(config.ALTMAN_OUTPUT_COLS),
    }

    return df_out, report
