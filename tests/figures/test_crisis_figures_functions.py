from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bankruptcy_prediction.figures.crisis_figures_functions import (
    plot_crisis_recall_top5,
    plot_crisis_roc_auc,
)

ROC_BASELINE = 0.7
ROC_GFC = 0.6
RECALL_BASELINE = 0.3
RECALL_GFC = 0.2


def test_crisis_figures_write_files(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "period": ["baseline", "gfc"],
            "model": ["a", "a"],
            "roc_auc": [ROC_BASELINE, ROC_GFC],
            "recall_top_5pct": [RECALL_BASELINE, RECALL_GFC],
        }
    )

    out_roc = tmp_path / "roc.png"
    out_rec = tmp_path / "rec.png"

    plot_crisis_roc_auc(df, out_roc)
    plot_crisis_recall_top5(df, out_rec)

    assert out_roc.exists()
    assert out_rec.exists()


def test_crisis_figures_require_columns(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {"period": ["baseline"], "model": ["a"], "roc_auc": [ROC_BASELINE]}
    )
    out = tmp_path / "x.png"

    with pytest.raises(ValueError, match="Missing required columns"):
        plot_crisis_recall_top5(df, out)
