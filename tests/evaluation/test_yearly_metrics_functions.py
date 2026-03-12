from __future__ import annotations

import math

import pandas as pd
import pytest

from bankruptcy_prediction.evaluation.yearly_metrics_functions import (
    _flatten_metrics,
    compute_metrics_by_year,
)

MODEL_NAME = "demo_model"
YEAR_COL = "fyear"
TARGET_COL = "failure"
SCORE_COL = "score"

YEAR_2000 = 2000
YEAR_2001 = 2001

EXPECTED_ONE = 1
EXPECTED_TWO = 2
EXPECTED_FOUR = 4
EXPECTED_FIVE = 5

ZERO_FLOAT = 0.0
ONE_FLOAT = 1.0

N_USED_FLOAT = 2.0
ROC_AUC_EXAMPLE = 0.75
PR_AUC_EXAMPLE = 0.25
RECALL_HALF = 0.5


def _demo_df() -> pd.DataFrame:
    years = [YEAR_2000] * EXPECTED_FIVE + [YEAR_2001] * EXPECTED_FOUR
    target = [0, 0, 1, 0, 1, 0, 1, 0, 0]
    score = [0.1, 0.2, 0.9, 0.3, 0.8, 0.1, 0.7, 0.2, 0.4]
    return pd.DataFrame({YEAR_COL: years, TARGET_COL: target, SCORE_COL: score})


def test_flatten_metrics_returns_csv_friendly_columns() -> None:
    metrics = {
        "n_used": EXPECTED_TWO,
        "roc_auc": 0.75,
        "pr_auc": 0.25,
        "recall_top_50pct": 0.5,
        "confusion_top_50pct": {"tn": 1, "fp": 0, "fn": 1, "tp": 1},
    }

    result = _flatten_metrics(metrics)

    assert result["n_used"] == N_USED_FLOAT
    assert result["roc_auc"] == ROC_AUC_EXAMPLE
    assert result["pr_auc"] == PR_AUC_EXAMPLE
    assert result["recall_top_50pct"] == RECALL_HALF
    assert result["confusion_top_50pct_tn"] == ONE_FLOAT
    assert result["confusion_top_50pct_fp"] == ZERO_FLOAT
    assert result["confusion_top_50pct_fn"] == ONE_FLOAT
    assert result["confusion_top_50pct_tp"] == ONE_FLOAT


@pytest.mark.unit
def test_compute_metrics_by_year_returns_one_row_per_year() -> None:
    df = _demo_df()

    out = compute_metrics_by_year(
        df=df,
        model_name=MODEL_NAME,
        year_col=YEAR_COL,
        target_col=TARGET_COL,
        score_col=SCORE_COL,
    )

    assert out.shape[0] == EXPECTED_TWO
    assert out["model"].unique().tolist() == [MODEL_NAME]
    assert sorted(out["year"].astype(int).tolist()) == [YEAR_2000, YEAR_2001]


@pytest.mark.unit
def test_compute_metrics_by_year_includes_counts_and_metrics_columns() -> None:
    df = _demo_df()

    out = compute_metrics_by_year(
        df=df,
        model_name=MODEL_NAME,
        year_col=YEAR_COL,
        target_col=TARGET_COL,
        score_col=SCORE_COL,
    )

    required_cols = {"model", "year", "n_obs", "n_failures", "roc_auc", "pr_auc"}
    assert required_cols.issubset(set(out.columns))

    row_2000 = out.loc[out["year"] == YEAR_2000].iloc[0]
    row_2001 = out.loc[out["year"] == YEAR_2001].iloc[0]

    assert int(row_2000["n_obs"]) == EXPECTED_FIVE
    assert int(row_2000["n_failures"]) == EXPECTED_TWO

    assert int(row_2001["n_obs"]) == EXPECTED_FOUR
    assert int(row_2001["n_failures"]) >= 0

    roc_2000 = float(row_2000["roc_auc"])
    pr_2000 = float(row_2000["pr_auc"])
    assert math.isnan(roc_2000) or (ZERO_FLOAT <= roc_2000 <= ONE_FLOAT)
    assert math.isnan(pr_2000) or (ZERO_FLOAT <= pr_2000 <= ONE_FLOAT)


@pytest.mark.unit
def test_compute_metrics_by_year_handles_missing_years_and_scores() -> None:
    df = pd.DataFrame(
        {
            YEAR_COL: [YEAR_2000, YEAR_2000, pd.NA, YEAR_2001],
            TARGET_COL: [0, 1, 1, 0],
            SCORE_COL: [0.2, pd.NA, 0.9, 0.1],
        }
    )

    out = compute_metrics_by_year(
        df=df,
        model_name=MODEL_NAME,
        year_col=YEAR_COL,
        target_col=TARGET_COL,
        score_col=SCORE_COL,
    )

    years = sorted(out["year"].astype(int).tolist())
    assert years == [YEAR_2000, YEAR_2001]

    row_2000 = out.loc[out["year"] == YEAR_2000].iloc[0]
    assert int(row_2000["n_obs"]) == EXPECTED_TWO
    assert int(row_2000["n_failures"]) == EXPECTED_ONE


@pytest.mark.unit
def test_compute_metrics_by_year_returns_empty_for_no_valid_years() -> None:
    df = pd.DataFrame(
        {
            YEAR_COL: [pd.NA, pd.NA],
            TARGET_COL: [0, 1],
            SCORE_COL: [0.2, 0.8],
        }
    )

    out = compute_metrics_by_year(
        df=df,
        model_name=MODEL_NAME,
        year_col=YEAR_COL,
        target_col=TARGET_COL,
        score_col=SCORE_COL,
    )

    assert out.empty
