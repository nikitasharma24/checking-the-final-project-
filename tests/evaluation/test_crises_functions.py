from __future__ import annotations

import pandas as pd

from bankruptcy_prediction.evaluation.crises_functions import (
    _crisis_years,
    _filter_year_window,
    _flatten_metrics,
    compute_metrics_by_crisis,
)

ROC_AUC_EXAMPLE = 0.75
PR_AUC_EXAMPLE = 0.25
ONE_FLOAT = 1.0
ZERO_FLOAT = 0.0

YEAR_2007 = 2007
YEAR_2008 = 2008
YEAR_2009 = 2009
YEAR_2010 = 2010
YEAR_2020 = 2020
YEAR_2021 = 2021
YEAR_2022 = 2022

EXPECTED_ONE = 1
EXPECTED_TWO = 2
EXPECTED_THREE = 3

TOP_SHARE_HALF = 0.5
MODEL_NAME = "demo"


def test_filter_year_window_keeps_inclusive_range() -> None:
    df = pd.DataFrame({"fyear": [YEAR_2007, YEAR_2008, YEAR_2009, YEAR_2010]})

    result = _filter_year_window(df, "fyear", YEAR_2008, YEAR_2009)

    assert result["fyear"].tolist() == [YEAR_2008, YEAR_2009]


def test_crisis_years_collects_all_years() -> None:
    crisis_windows = {"gfc": (YEAR_2008, YEAR_2009), "covid": (YEAR_2020, YEAR_2021)}

    result = _crisis_years(crisis_windows)

    assert result == {YEAR_2008, YEAR_2009, YEAR_2020, YEAR_2021}


def test_flatten_metrics_returns_csv_friendly_columns() -> None:
    metrics = {
        "n_used": EXPECTED_TWO,
        "roc_auc": 0.75,
        "pr_auc": 0.25,
        "recall_top_50pct": 0.5,
        "confusion_top_50pct": {"tn": 1, "fp": 0, "fn": 1, "tp": 1},
    }

    result = _flatten_metrics(metrics)

    assert result["n_used"] == float(EXPECTED_TWO)
    assert result["roc_auc"] == ROC_AUC_EXAMPLE
    assert result["pr_auc"] == PR_AUC_EXAMPLE
    assert result["recall_top_50pct"] == TOP_SHARE_HALF
    assert result["confusion_top_50pct_tn"] == ONE_FLOAT
    assert result["confusion_top_50pct_fp"] == ZERO_FLOAT
    assert result["confusion_top_50pct_fn"] == ONE_FLOAT
    assert result["confusion_top_50pct_tp"] == ONE_FLOAT


def test_compute_metrics_by_crisis_returns_expected_period_rows() -> None:
    df = pd.DataFrame(
        {
            "fyear": [
                YEAR_2007,
                YEAR_2008,
                YEAR_2009,
                YEAR_2010,
                YEAR_2020,
                YEAR_2021,
                YEAR_2022,
            ],
            "failure": [0, 1, 0, 0, 1, 0, 0],
            "score": [0.1, 0.9, 0.2, 0.3, 0.8, 0.4, 0.2],
        }
    )
    crisis_windows = {"gfc": (YEAR_2008, YEAR_2009), "covid": (YEAR_2020, YEAR_2021)}

    out = compute_metrics_by_crisis(
        df,
        model_name=MODEL_NAME,
        score_col="score",
        year_col="fyear",
        target_col="failure",
        crisis_windows=crisis_windows,
        top_shares=(TOP_SHARE_HALF,),
    )

    periods = set(out["period"].tolist())
    assert periods == {"gfc", "covid", "non_crisis"}

    required_cols = {
        "model",
        "period",
        "start_year",
        "end_year",
        "n_used",
        "roc_auc",
        "pr_auc",
        "recall_top_50pct",
        "confusion_top_50pct_tn",
        "confusion_top_50pct_fp",
        "confusion_top_50pct_fn",
        "confusion_top_50pct_tp",
    }
    assert required_cols.issubset(set(out.columns))


def test_non_crisis_excludes_crisis_years_and_counts_rows() -> None:
    df = pd.DataFrame(
        {
            "fyear": [YEAR_2007, YEAR_2008, YEAR_2009, YEAR_2010],
            "failure": [0, 1, 0, 0],
            "score": [0.1, 0.9, 0.2, 0.3],
        }
    )
    crisis_windows = {"gfc": (YEAR_2008, YEAR_2009)}

    out = compute_metrics_by_crisis(
        df,
        model_name=MODEL_NAME,
        score_col="score",
        year_col="fyear",
        target_col="failure",
        crisis_windows=crisis_windows,
        top_shares=(TOP_SHARE_HALF,),
    )

    row = out.loc[out["period"] == "non_crisis"].iloc[0]
    assert int(row["n_used"]) == EXPECTED_TWO


def test_compute_metrics_by_crisis_handles_missing_years() -> None:
    df = pd.DataFrame(
        {
            "fyear": [YEAR_2008, None, YEAR_2009, YEAR_2010],
            "failure": [0, 1, 0, 0],
            "score": [0.1, 0.9, 0.2, 0.3],
        }
    )
    crisis_windows = {"gfc": (YEAR_2008, YEAR_2009)}

    out = compute_metrics_by_crisis(
        df,
        model_name=MODEL_NAME,
        score_col="score",
        year_col="fyear",
        target_col="failure",
        crisis_windows=crisis_windows,
        top_shares=(TOP_SHARE_HALF,),
    )

    assert (out["period"] == "gfc").any()
    assert (out["period"] == "non_crisis").any()
    assert out.shape[0] == EXPECTED_TWO
