from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bankruptcy_prediction.figures.time_figures_functions import (
    plot_pr_auc_by_year_classical,
    plot_pr_auc_by_year_trained,
    plot_roc_auc_by_year_classical,
    plot_roc_auc_by_year_trained,
)

YEAR_ONE = 2017
YEAR_TWO = 2018
ROC_AUC_A_ONE = 0.70
ROC_AUC_A_TWO = 0.72
ROC_AUC_B_ONE = 0.60
ROC_AUC_B_TWO = 0.61
PR_AUC_A_ONE = 0.05
PR_AUC_A_TWO = 0.06
PR_AUC_B_ONE = 0.04
PR_AUC_B_TWO = 0.045


def test_time_figures_write_files_for_classical_and_trained(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "year": [YEAR_ONE, YEAR_TWO, YEAR_ONE, YEAR_TWO],
            "model": ["altman", "altman", "logit", "logit"],
            "roc_auc": [
                ROC_AUC_A_ONE,
                ROC_AUC_A_TWO,
                ROC_AUC_B_ONE,
                ROC_AUC_B_TWO,
            ],
            "pr_auc": [
                PR_AUC_A_ONE,
                PR_AUC_A_TWO,
                PR_AUC_B_ONE,
                PR_AUC_B_TWO,
            ],
        }
    )

    out_roc_classical = tmp_path / "roc_classical.png"
    out_roc_trained = tmp_path / "roc_trained.png"
    out_pr_classical = tmp_path / "pr_classical.png"
    out_pr_trained = tmp_path / "pr_trained.png"

    plot_roc_auc_by_year_classical(
        df,
        out_path=out_roc_classical,
        crisis_windows=None,
    )
    plot_roc_auc_by_year_trained(
        df,
        out_path=out_roc_trained,
        crisis_windows=None,
    )
    plot_pr_auc_by_year_classical(
        df,
        out_path=out_pr_classical,
        crisis_windows=None,
    )
    plot_pr_auc_by_year_trained(
        df,
        out_path=out_pr_trained,
        crisis_windows=None,
    )

    assert out_roc_classical.exists()
    assert out_roc_trained.exists()
    assert out_pr_classical.exists()
    assert out_pr_trained.exists()


def test_time_figures_require_columns(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {"year": [YEAR_ONE], "model": ["altman"], "roc_auc": [ROC_AUC_A_ONE]}
    )
    out = tmp_path / "x.png"

    with pytest.raises(ValueError, match="Missing required columns"):
        plot_pr_auc_by_year_classical(df, out_path=out, crisis_windows=None)


def test_time_figures_raise_if_family_has_no_matching_models(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "year": [YEAR_ONE, YEAR_TWO],
            "model": ["other_model", "other_model"],
            "roc_auc": [ROC_AUC_A_ONE, ROC_AUC_A_TWO],
            "pr_auc": [PR_AUC_A_ONE, PR_AUC_A_TWO],
        }
    )
    out = tmp_path / "x.png"

    with pytest.raises(ValueError, match="No matching model columns found"):
        plot_roc_auc_by_year_classical(df, out_path=out, crisis_windows=None)
