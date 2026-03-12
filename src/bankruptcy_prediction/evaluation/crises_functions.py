from __future__ import annotations

from typing import Any

import pandas as pd

from bankruptcy_prediction.config import EVAL_TOP_SHARES
from bankruptcy_prediction.evaluation.evaluation_functions import evaluate_model


def _filter_year_window(
    df: pd.DataFrame,
    year_col: str,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Return subset of df restricted to an inclusive year window."""
    years = pd.to_numeric(df[year_col], errors="coerce").astype("Int64")
    mask = years.notna() & years.between(start_year, end_year, inclusive="both")
    return df.loc[mask].copy()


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


def _crisis_years(crisis_windows: dict[str, tuple[int, int]]) -> set[int]:
    """Return the set of all years covered by any crisis window."""
    years: set[int] = set()
    for start, end in crisis_windows.values():
        years.update(range(int(start), int(end) + 1))
    return years


def compute_metrics_by_crisis(
    df: pd.DataFrame,
    *,
    model_name: str,
    score_col: str,
    year_col: str,
    target_col: str,
    crisis_windows: dict[str, tuple[int, int]],
    top_shares: tuple[float, ...] = EVAL_TOP_SHARES,
) -> pd.DataFrame:
    """Compute evaluation metrics for each crisis window and non-crisis baseline.

    Args:
        df: Prediction dataframe containing year, target, and score columns.
        model_name: Name of model for labeling.
        score_col: Column containing risk score (higher = higher risk).
        year_col: Year column name.
        target_col: Binary outcome column.
        crisis_windows: Mapping of crisis name to (start_year, end_year).
        top_shares: Top-share thresholds used in evaluation.

    Returns:
        DataFrame with one row per crisis period plus a non-crisis baseline row.
    """
    results: list[dict[str, Any]] = []

    for crisis_name, (start, end) in crisis_windows.items():
        df_crisis = _filter_year_window(df, year_col, int(start), int(end))

        metrics_raw = evaluate_model(
            y_true=df_crisis[target_col],
            y_score=df_crisis[score_col],
            top_shares=top_shares,
        )
        metrics = _flatten_metrics(metrics_raw)

        row: dict[str, Any] = {
            "model": model_name,
            "period": crisis_name,
            "start_year": int(start),
            "end_year": int(end),
        }
        row.update(metrics)
        results.append(row)

    years_in_crisis = _crisis_years(crisis_windows)
    years_all = pd.to_numeric(df[year_col], errors="coerce").astype("Int64")
    baseline_mask = years_all.notna() & (~years_all.isin(years_in_crisis))
    df_baseline = df.loc[baseline_mask].copy()

    metrics_raw = evaluate_model(
        y_true=df_baseline[target_col],
        y_score=df_baseline[score_col],
        top_shares=top_shares,
    )
    metrics = _flatten_metrics(metrics_raw)

    baseline_row: dict[str, Any] = {
        "model": model_name,
        "period": "non_crisis",
        "start_year": pd.NA,
        "end_year": pd.NA,
    }
    baseline_row.update(metrics)
    results.append(baseline_row)

    return pd.DataFrame(results)
