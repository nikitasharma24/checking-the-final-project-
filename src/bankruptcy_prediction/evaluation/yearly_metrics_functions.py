from __future__ import annotations

from typing import Any

import pandas as pd

from bankruptcy_prediction.config import EVAL_TOP_SHARES
from bankruptcy_prediction.evaluation.evaluation_functions import evaluate_model


def _flatten_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Flatten evaluate_model output to a CSV-friendly dict of floats."""
    out: dict[str, float] = {}

    out["n_used"] = float(metrics.get("n_used", float("nan")))
    out["roc_auc"] = float(metrics.get("roc_auc", float("nan")))
    out["pr_auc"] = float(metrics.get("pr_auc", float("nan")))

    for key, value in metrics.items():
        if key.startswith("recall_top_") and isinstance(value, (int, float)):
            out[key] = float(value)

    for key, value in metrics.items():
        if not key.startswith("confusion_top_"):
            continue
        if not isinstance(value, dict):
            continue

        for part in ("tn", "fp", "fn", "tp"):
            out[f"{key}_{part}"] = float(value.get(part, float("nan")))

    return out


def compute_metrics_by_year(
    df: pd.DataFrame,
    *,
    model_name: str,
    year_col: str,
    target_col: str,
    score_col: str,
    top_shares: tuple[float, ...] = EVAL_TOP_SHARES,
) -> pd.DataFrame:
    """Compute evaluation metrics separately for each year.

    Args:
        df: Prediction dataframe containing year, target, and score columns.
        model_name: Model name for labeling output.
        year_col: Column name for year.
        target_col: Column name for binary outcome.
        score_col: Column name for risk score (higher = higher risk).
        top_shares: Top-share thresholds used in evaluation.

    Returns:
        DataFrame with one row per year and flattened evaluation metrics.
    """
    out_rows: list[dict[str, Any]] = []

    years = (
        pd.to_numeric(df[year_col], errors="coerce")
        .dropna()
        .astype("Int64")
        .sort_values()
        .unique()
        .tolist()
    )

    for year in years:
        dfi = df.loc[df[year_col] == year].copy()

        metrics_raw = evaluate_model(
            y_true=dfi[target_col],
            y_score=dfi[score_col],
            top_shares=top_shares,
        )
        metrics = _flatten_metrics(metrics_raw)

        y = pd.to_numeric(dfi[target_col], errors="coerce")
        n_obs = int(y.notna().sum())
        n_failures = int(y.fillna(0).astype(int).sum())

        row: dict[str, Any] = {
            "model": model_name,
            "year": int(year),
            "n_obs": n_obs,
            "n_failures": n_failures,
        }
        row.update(metrics)
        out_rows.append(row)

    return pd.DataFrame(out_rows)
