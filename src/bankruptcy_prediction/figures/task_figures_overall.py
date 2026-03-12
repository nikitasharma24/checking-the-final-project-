from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import BLD_FIGURES, BLD_TABLES
from bankruptcy_prediction.figures import overall_figures_functions
from bankruptcy_prediction.figures.overall_figures_functions import (
    plot_overall_pr_auc,
    plot_overall_recall_top5,
    plot_overall_roc_auc,
)

TABLE_PERFORMANCE: Path = BLD_TABLES / "table_model_performance.csv"

FIG_ROC_AUC: Path = BLD_FIGURES / "overall_roc_auc_by_model.png"
FIG_PR_AUC: Path = BLD_FIGURES / "overall_pr_auc_by_model.png"
FIG_RECALL_TOP5: Path = BLD_FIGURES / "overall_recall_top5_by_model.png"

DEPENDS_ON: dict[str, Path] = {
    "table": TABLE_PERFORMANCE,
    "code": Path(overall_figures_functions.__file__),
}


@pytask.task
def task_figures_overall(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: tuple[Path, Path, Path] = (FIG_ROC_AUC, FIG_PR_AUC, FIG_RECALL_TOP5),
) -> None:
    """Generate overall comparison figures from the unified performance table."""
    df = pd.read_csv(depends_on["table"])

    required = {"model", "roc_auc", "pr_auc", "recall_top_5pct"}
    missing = required.difference(df.columns)
    if missing:
        msg = f"table_model_performance.csv missing required columns: {sorted(missing)}"
        raise ValueError(msg)

    fig_roc, fig_pr, fig_rec5 = produces
    plot_overall_roc_auc(df, fig_roc)
    plot_overall_pr_auc(df, fig_pr)
    plot_overall_recall_top5(df, fig_rec5)
