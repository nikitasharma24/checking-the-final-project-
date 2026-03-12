from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bankruptcy_prediction import config


def _to_float(sr: pd.Series) -> pd.Series:
    """Coerce a Series to pandas Float64 with invalid values set to NA."""
    return pd.to_numeric(sr, errors="coerce").astype("Float64")


def _missing_required_columns(df: pd.DataFrame) -> list[str]:
    """Return missing required Ohlson input columns."""
    return [col for col in config.OHLSON_FEATURES if col not in df.columns]


def _sigmoid(sr: pd.Series) -> pd.Series:
    """Compute the logistic sigmoid in a numerically stable way."""
    x = _to_float(sr)
    out = pd.Series(pd.NA, index=x.index, dtype="Float64")

    mask = x.notna()
    if not bool(mask.any()):
        return out

    x_np = x[mask].to_numpy(dtype=float)

    pos = x_np >= 0
    res = np.empty_like(x_np)

    res[pos] = 1.0 / (1.0 + np.exp(-x_np[pos]))
    exp_x = np.exp(x_np[~pos])
    res[~pos] = exp_x / (1.0 + exp_x)

    out.loc[mask] = res
    return out.astype("Float64")


def _compute_ohlson_oscore(df: pd.DataFrame) -> pd.Series:
    """Compute the Ohlson (1980) O-score index."""
    o = (
        -1.32
        - 0.407 * _to_float(df["size"])
        + 6.03 * _to_float(df["tl_ta"])
        - 1.43 * _to_float(df["wc_ta"])
        + 0.0757 * _to_float(df["cl_ca"])
        - 1.72 * _to_float(df["oeneg"])
        - 2.37 * _to_float(df["roa"])
        - 1.83 * _to_float(df["futl"])
        + 0.285 * _to_float(df["intwo"])
        - 0.521 * _to_float(df["chin"])
    )
    return o.astype("Float64")


def add_ohlson_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add Ohlson O-score, probability, and risk score to a model-base panel.

    The function computes the Ohlson (1980) accounting-based distress score from
    preconstructed model inputs, converts it to a probability using the logistic
    sigmoid, and adds three output columns: `ohlson_oscore`, `ohlson_prob`, and
    `ohlson_risk`. In this project, `ohlson_risk` is defined to equal the
    predicted probability so that higher values correspond to higher bankruptcy
    risk.

    Args:
        df: Firm-year model base with the required Ohlson input features.

    Returns:
        A tuple `(df_out, report)` where `df_out` is a copy of the input with
        Ohlson outputs added, and `report` summarizes row count, missing-score
        coverage, equation metadata, input/output names, and coefficients.
    """
    missing = _missing_required_columns(df)
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    df_out = df.copy()

    oscore = _compute_ohlson_oscore(df_out)
    prob = _sigmoid(oscore)
    risk = prob.astype("Float64")

    df_out[config.OHLSON_OUTPUT_COLS[0]] = oscore
    df_out[config.OHLSON_OUTPUT_COLS[1]] = prob
    df_out[config.OHLSON_OUTPUT_COLS[2]] = risk

    report: dict[str, Any] = {
        "n_rows": len(df_out),
        "n_missing_ohlson_oscore": int(oscore.isna().sum()),
        "share_missing_ohlson_oscore": float(oscore.isna().mean()),
        "equation": "Ohlson (1980) O-score per project specification",
        "inputs": list(config.OHLSON_FEATURES),
        "outputs": list(config.OHLSON_OUTPUT_COLS),
        "risk_score": "ohlson_risk = ohlson_prob",
        "coefficients": {
            "intercept": -1.32,
            "size": -0.407,
            "tl_ta": 6.03,
            "wc_ta": -1.43,
            "cl_ca": 0.0757,
            "oeneg": -1.72,
            "roa": -2.37,
            "futl": -1.83,
            "intwo": 0.285,
            "chin": -0.521,
        },
    }

    return df_out, report
