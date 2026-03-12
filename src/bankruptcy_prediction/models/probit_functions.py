from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.families.links import Probit


@dataclass(frozen=True)
class ProbitArtifacts:
    """Artifacts produced by probit training."""

    model: Any
    scaler: StandardScaler
    report: dict[str, Any]


def _to_float_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a DataFrame to pandas Float64 with invalid values set to NA."""
    out = df.copy()
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Float64")
    return out


def _missing_required_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Return missing required columns."""
    return [col for col in cols if col not in df.columns]


def _make_time_masks(
    df: pd.DataFrame,
    *,
    year_col: str,
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
) -> dict[str, pd.Series]:
    """Create boolean masks for time-based train and test splits."""
    years = pd.to_numeric(df[year_col], errors="coerce").astype("Int64")
    train = years.between(train_start, train_end, inclusive="both").fillna(value=False)
    test = years.between(test_start, test_end, inclusive="both").fillna(value=False)
    return {"train": train, "test": test}


def _finite_rows_mask(x: pd.DataFrame) -> pd.Series:
    """Return a mask for rows where all feature values are finite."""
    x_num = _to_float_frame(x)
    arr = x_num.to_numpy(dtype=float, copy=False)
    ok = np.isfinite(arr).all(axis=1)
    return pd.Series(ok, index=x.index)


def _compute_class_weights(y: np.ndarray) -> np.ndarray:
    """Compute inverse-prevalence weights for rare events."""
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    w_pos = (neg / pos) if pos > 0.0 else 1.0
    return np.where(y == 1, w_pos, 1.0).astype(float)


def fit_probit(
    df: pd.DataFrame,
    *,
    year_col: str,
    target_col: str,
    feature_cols: list[str],
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
    use_class_weights: bool,
    seed: int,
) -> ProbitArtifacts:
    """Fit a probit benchmark on a time-based training split.

    The model is estimated as a generalized linear model with Binomial family and
    Probit link. Features are standardized using a scaler fit on the training
    rows only. Rows with non-finite feature values are excluded from estimation.

    Args:
        df: Model base dataframe containing features and the target.
        year_col: Column containing fiscal year.
        target_col: Column containing the binary failure indicator.
        feature_cols: Feature columns used by the benchmark model.
        train_start: First training year, inclusive.
        train_end: Last training year, inclusive.
        test_start: First test year, inclusive.
        test_end: Last test year, inclusive.
        use_class_weights: Whether to apply inverse-prevalence weights.
        seed: Random seed for deterministic behavior.

    Returns:
        ProbitArtifacts containing the fitted result, scaler, and report.
    """
    missing = _missing_required_columns(df, [year_col, target_col, *feature_cols])
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    masks = _make_time_masks(
        df,
        year_col=year_col,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
    )

    x_all = _to_float_frame(df[feature_cols])
    y_all = pd.to_numeric(df[target_col], errors="coerce").astype("Int64")

    finite = _finite_rows_mask(x_all)
    train_rows = masks["train"] & finite & y_all.notna()

    x_train = x_all.loc[train_rows].to_numpy(dtype=float, copy=False)
    y_train = y_all.loc[train_rows].to_numpy(dtype=int, copy=False)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_train_sm = sm.add_constant(x_train_scaled, has_constant="add")

    rng = np.random.default_rng(seed)
    _ = rng.random(1)

    weights = (
        _compute_class_weights(y_train)
        if use_class_weights
        else np.ones(len(y_train), dtype=float)
    )

    model = sm.GLM(
        y_train.astype(float),
        x_train_sm,
        family=Binomial(link=Probit()),
        freq_weights=weights,
    )
    res = model.fit()

    report: dict[str, Any] = {
        "n_total": len(df),
        "n_train": len(y_train),
        "train_years": [int(train_start), int(train_end)],
        "test_years": [int(test_start), int(test_end)],
        "features": list(feature_cols),
        "use_class_weights": bool(use_class_weights),
        "converged": bool(getattr(res, "converged", True)),
    }

    return ProbitArtifacts(model=res, scaler=scaler, report=report)


def predict_probit_prob(
    df: pd.DataFrame,
    *,
    artifacts: ProbitArtifacts,
    feature_cols: list[str],
) -> pd.Series:
    """Predict failure probabilities aligned to df.index.

    Rows with non-finite feature values receive missing predictions.

    Args:
        df: Model base dataframe.
        artifacts: Fitted probit artifacts.
        feature_cols: Feature columns used by the model.

    Returns:
        Predicted probabilities as pandas Float64 in [0, 1].
    """
    x = _to_float_frame(df[feature_cols])
    ok = _finite_rows_mask(x)

    out = pd.Series(pd.NA, index=df.index, dtype="Float64")
    if not bool(ok.any()):
        return out

    x_ok = x.loc[ok].to_numpy(dtype=float, copy=False)
    x_scaled = artifacts.scaler.transform(x_ok)
    x_sm = sm.add_constant(x_scaled, has_constant="add")

    p = artifacts.model.predict(x_sm).astype(float)
    out.loc[ok] = p
    return out.clip(lower=0.0, upper=1.0).astype("Float64")
