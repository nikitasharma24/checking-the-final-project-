from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bankruptcy_prediction.figures.overall_figures_functions import (
    plot_overall_pr_auc,
    plot_overall_recall_top5,
    plot_overall_roc_auc,
)

ROC_AUC_A = 0.7
ROC_AUC_B = 0.6
PR_AUC_A = 0.05
PR_AUC_B = 0.04
RECALL_TOP5_A = 0.3
RECALL_TOP5_B = 0.2


def test_overall_figures_write_files(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "model": ["a", "b"],
            "roc_auc": [ROC_AUC_A, ROC_AUC_B],
            "pr_auc": [PR_AUC_A, PR_AUC_B],
            "recall_top_5pct": [RECALL_TOP5_A, RECALL_TOP5_B],
        }
    )

    out_roc = tmp_path / "roc.png"
    out_pr = tmp_path / "pr.png"
    out_rec = tmp_path / "rec.png"

    plot_overall_roc_auc(df, out_roc)
    plot_overall_pr_auc(df, out_pr)
    plot_overall_recall_top5(df, out_rec)

    assert out_roc.exists()
    assert out_pr.exists()
    assert out_rec.exists()


def test_overall_figures_require_columns(tmp_path: Path) -> None:
    df = pd.DataFrame({"model": ["a", "b"], "roc_auc": [ROC_AUC_A, ROC_AUC_B]})
    out = tmp_path / "x.png"

    with pytest.raises(ValueError, match="Missing required columns"):
        plot_overall_pr_auc(df, out)
