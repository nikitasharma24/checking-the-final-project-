from __future__ import annotations

from typing import Any

import pandas as pd
from scipy.stats import norm

from bankruptcy_prediction import config


def _to_float(sr: pd.Series) -> pd.Series:
    """Coerce a Series to pandas Float64 with invalid values set to NA."""
    return pd.to_numeric(sr, errors="coerce").astype("Float64")


def _missing_required_columns(df: pd.DataFrame) -> list[str]:
    """Return missing required Zmijewski input columns."""
    return [col for col in config.ZMIJEWSKI_FEATURES if col not in df.columns]


def _compute_z(roa: pd.Series, lev: pd.Series, liq: pd.Series) -> pd.Series:
    """Compute Zmijewski (1984) probit index."""
    z = (
        -4.336
        - 4.513 * _to_float(roa)
        + 5.679 * _to_float(lev)
        + 0.004 * _to_float(liq)
    )
    return z.astype("Float64")


def _normal_cdf(sr: pd.Series) -> pd.Series:
    """Compute standard normal CDF on a nullable Float64 series."""
    x = _to_float(sr)
    out = pd.Series(pd.NA, index=x.index, dtype="Float64")

    mask = x.notna()
    if not bool(mask.any()):
        return out

    x_np = x[mask].to_numpy(dtype=float)
    out.loc[mask] = norm.cdf(x_np)
    return out.astype("Float64")


def add_zmijewski_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add Zmijewski index, probability, and risk score to a model-base panel.

    Model:
        Z = -4.336 - 4.513*ROA + 5.679*LEV + 0.004*LIQ
        P = Phi(Z)

    Variable mapping in this project:
        ROA = ni/at
        LEV = lt/at
        LIQ = act/lct

    Design decisions:
        - No rows are dropped.
        - Missing inputs propagate to missing Z and probability.
        - Risk is defined as zmijewski_risk = zmijewski_prob (higher = riskier).

    Args:
        df: Firm-year model base with required Zmijewski inputs.

    Returns:
        (df_out, report) where df_out adds:
            - zmijewski_z (Float64)
            - zmijewski_prob (Float64)
            - zmijewski_risk (Float64)
        and report summarizes coverage, inputs/outputs, and coefficients.
    """
    missing = _missing_required_columns(df)
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    df_out = df.copy()

    z = _compute_z(roa=df_out["roa"], lev=df_out["tl_ta"], liq=df_out["ca_cl"])
    prob = _normal_cdf(z)
    risk = prob.astype("Float64")

    df_out[config.ZMIJEWSKI_OUTPUT_COLS[0]] = z
    df_out[config.ZMIJEWSKI_OUTPUT_COLS[1]] = prob
    df_out[config.ZMIJEWSKI_OUTPUT_COLS[2]] = risk

    report: dict[str, Any] = {
        "n_rows": len(df_out),
        "n_missing_zmijewski_z": int(z.isna().sum()),
        "share_missing_zmijewski_z": float(z.isna().mean()),
        "inputs": list(config.ZMIJEWSKI_FEATURES),
        "outputs": list(config.ZMIJEWSKI_OUTPUT_COLS),
        "risk_score": "zmijewski_risk = zmijewski_prob",
        "coefficients": {
            "intercept": -4.336,
            "roa": -4.513,
            "lev": 5.679,
            "liq": 0.004,
        },
        "input_definitions": {"roa": "ni/at", "lev": "lt/at", "liq": "act/lct"},
    }

    return df_out, report
