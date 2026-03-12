from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class NeuralNetworkArtifacts:
    """Artifacts produced by neural network training."""

    model: MLPClassifier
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
    train = years.between(train_start, train_end, inclusive="both")
    test = years.between(test_start, test_end, inclusive="both")
    return {"train": train.fillna(value=False), "test": test.fillna(value=False)}


def _finite_rows_mask(x: pd.DataFrame) -> pd.Series:
    """Return a mask for rows where all feature values are finite."""
    x_num = _to_float_frame(x)
    arr = x_num.to_numpy(dtype=float, copy=False)
    ok = np.isfinite(arr).all(axis=1)
    return pd.Series(ok, index=x.index)


def fit_neural_network_model(
    df: pd.DataFrame,
    *,
    year_col: str,
    target_col: str,
    feature_cols: list[str],
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
    seed: int,
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    max_iter: int,
    early_stopping: bool = True,
) -> NeuralNetworkArtifacts:
    """Fit a neural network classifier on a time-based training split.

    The model uses sklearn's MLPClassifier. Features are standardized using a
    scaler fit on training rows only. Rows with non-finite feature values are
    excluded from fitting, and predictions for such rows should be missing.

    Args:
        df: Model base dataframe containing features and the target.
        year_col: Column containing fiscal year.
        target_col: Column containing the binary failure indicator.
        feature_cols: Feature columns used by the model.
        train_start: First training year, inclusive.
        train_end: Last training year, inclusive.
        test_start: First test year, inclusive.
        test_end: Last test year, inclusive.
        seed: Random seed for deterministic behavior.
        hidden_layer_sizes: Hidden layer configuration.
        alpha: L2 regularization strength.
        max_iter: Maximum number of training iterations.
        early_stopping: Whether to use early stopping on a validation split.

    Returns:
        NeuralNetworkArtifacts containing fitted model, scaler, and metadata.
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

    finite_mask = _finite_rows_mask(x_all)
    train_rows = masks["train"] & finite_mask & y_all.notna()

    x_train = x_all.loc[train_rows].to_numpy(dtype=float, copy=False)
    y_train = y_all.loc[train_rows].to_numpy(dtype=int, copy=False)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)

    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=max_iter,
        early_stopping=early_stopping,
        validation_fraction=0.10,
        n_iter_no_change=10,
        random_state=seed,
        shuffle=True,
    )

    model.fit(x_train_scaled, y_train)

    report: dict[str, Any] = {
        "n_total": len(df),
        "n_train": len(y_train),
        "n_train_dropped_nonfinite": int((masks["train"] & ~finite_mask).sum()),
        "train_years": [int(train_start), int(train_end)],
        "test_years": [int(test_start), int(test_end)],
        "features": list(feature_cols),
        "hidden_layer_sizes": list(hidden_layer_sizes),
        "alpha": float(alpha),
        "max_iter": int(max_iter),
        "early_stopping": bool(early_stopping),
        "n_iter_": int(getattr(model, "n_iter_", -1)),
        "loss_": float(getattr(model, "loss_", np.nan)),
        "classes_": [int(x) for x in getattr(model, "classes_", [])],
    }

    return NeuralNetworkArtifacts(model=model, scaler=scaler, report=report)


def predict_neural_network_probability(
    df: pd.DataFrame,
    *,
    artifacts: NeuralNetworkArtifacts,
    feature_cols: list[str],
) -> pd.Series:
    """Predict failure probabilities aligned with df.index.

    Rows with non-finite feature values receive missing predictions.

    Args:
        df: Model base dataframe.
        artifacts: Fitted neural network artifacts.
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

    proba = artifacts.model.predict_proba(x_scaled)
    class_index = list(artifacts.model.classes_).index(1)
    p = proba[:, class_index].astype(float)

    out.loc[ok] = p
    return out.clip(lower=0.0, upper=1.0).astype("Float64")
