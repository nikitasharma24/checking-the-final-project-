from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from bankruptcy_prediction import config


def _to_float_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a DataFrame to pandas Float64 with invalid values set to NA."""
    out = df.copy()
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Float64")
    return out


def _missing_required_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Return missing required columns."""
    return [col for col in cols if col not in df.columns]


def _split_masks_by_year(
    fyear: pd.Series,
    *,
    train_start: int,
    train_end: int,
    test_start: int,
    test_end: int,
) -> tuple[pd.Series, pd.Series]:
    """Create deterministic train and test masks from fiscal year bounds."""
    fy = pd.to_numeric(fyear, errors="coerce").astype("Int64")
    train = fy.between(train_start, train_end, inclusive="both")
    test = fy.between(test_start, test_end, inclusive="both")
    return train.fillna(value=False), test.fillna(value=False)


def _fit_logit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
    class_weight: str | None,
) -> LogisticRegression:
    """Fit a logistic regression model."""
    model = LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        random_state=seed,
        class_weight=class_weight,
    )
    model.fit(x_train, y_train)
    return model


def train_and_score_logit(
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
    use_class_weights: bool,
) -> tuple[pd.DataFrame, StandardScaler, LogisticRegression, dict[str, Any]]:
    """Train a logit benchmark on a time split and score all valid rows.

    Design decisions:
        - Train and test splits are time-based and inclusive on endpoints.
        - Standardization is fit on training rows only.
        - Rows with any missing feature receive NA predictions.
        - Risk is defined as logit_risk = logit_prob (higher = riskier).

    Args:
        df: Model base firm-year panel.
        year_col: Year column name.
        target_col: Binary target column name.
        feature_cols: Feature columns used for estimation.
        train_start: First training year, inclusive.
        train_end: Last training year, inclusive.
        test_start: First test year, inclusive.
        test_end: Last test year, inclusive.
        seed: Random seed for deterministic behavior.
        use_class_weights: Whether to use balanced class weights.

    Returns:
        A tuple `(df_out, scaler, model, report)` where `df_out` includes
        `logit_prob` and `logit_risk`.
    """
    missing = _missing_required_columns(df, [year_col, target_col, *feature_cols])
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    df_out = df.copy()

    x_all = _to_float_frame(df_out[feature_cols])
    y_all = pd.to_numeric(df_out[target_col], errors="coerce").astype("Int64")

    complete = x_all.notna().all(axis=1)
    train_mask, test_mask = _split_masks_by_year(
        df_out[year_col],
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
    )

    train_ok = train_mask & complete & y_all.notna()
    test_ok = test_mask & complete & y_all.notna()

    x_train = x_all.loc[train_ok].to_numpy(dtype=float, copy=False)
    y_train = y_all.loc[train_ok].to_numpy(dtype=int, copy=False)

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)

    class_weight = "balanced" if use_class_weights else None
    model = _fit_logit(x_train_s, y_train, seed=seed, class_weight=class_weight)

    prob = pd.Series(pd.NA, index=df_out.index, dtype="Float64")
    risk = pd.Series(pd.NA, index=df_out.index, dtype="Float64")

    if bool(complete.any()):
        x_valid = x_all.loc[complete].to_numpy(dtype=float, copy=False)
        x_valid_s = scaler.transform(x_valid)

        proba = model.predict_proba(x_valid_s)
        class_index = list(model.classes_).index(1)
        prob_valid = proba[:, class_index].astype(float)

        prob.loc[complete] = prob_valid
        risk.loc[complete] = prob_valid

    df_out[config.LOGIT_OUTPUT_COLS[0]] = prob.clip(lower=0.0, upper=1.0).astype(
        "Float64"
    )
    df_out[config.LOGIT_OUTPUT_COLS[1]] = risk.clip(lower=0.0, upper=1.0).astype(
        "Float64"
    )

    report: dict[str, Any] = {
        "n_rows": len(df_out),
        "inputs": list(feature_cols),
        "outputs": list(config.LOGIT_OUTPUT_COLS),
        "risk_score": "logit_risk = logit_prob",
        "split": {
            "train_years": [int(train_start), int(train_end)],
            "test_years": [int(test_start), int(test_end)],
        },
        "counts": {
            "n_features_complete": int(complete.sum()),
            "n_train_used": int(train_ok.sum()),
            "n_test_available": int(test_ok.sum()),
            "train_failures": int(y_all.loc[train_ok].sum(skipna=True)),
            "test_failures": int(y_all.loc[test_ok].sum(skipna=True)),
        },
        "missing": {
            "share_missing_logit_prob": float(
                df_out[config.LOGIT_OUTPUT_COLS[0]].isna().mean()
            ),
        },
        "model": {
            "type": "sklearn.LogisticRegression",
            "solver": "lbfgs",
            "max_iter": 2000,
            "seed": int(seed),
            "use_class_weights": bool(use_class_weights),
        },
    }

    return df_out, scaler, model, report
