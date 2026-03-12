from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import BLD_FIGURES, BLD_TABLES, CRISIS_WINDOWS
from bankruptcy_prediction.figures import time_figures_functions
from bankruptcy_prediction.figures.time_figures_functions import (
    plot_pr_auc_by_year_classical,
    plot_pr_auc_by_year_trained,
    plot_roc_auc_by_year_classical,
    plot_roc_auc_by_year_trained,
)

TABLE_BY_YEAR: Path = BLD_TABLES / "table_metrics_by_year.csv"

FIG_ROC_AUC_CLASSICAL: Path = BLD_FIGURES / "roc_auc_by_year_classical.png"
FIG_ROC_AUC_TRAINED: Path = BLD_FIGURES / "roc_auc_by_year_trained.png"
FIG_PR_AUC_CLASSICAL: Path = BLD_FIGURES / "pr_auc_by_year_classical.png"
FIG_PR_AUC_TRAINED: Path = BLD_FIGURES / "pr_auc_by_year_trained.png"

DEPENDS_ON: dict[str, Path] = {
    "table": TABLE_BY_YEAR,
    "code": Path(time_figures_functions.__file__),
}


@pytask.task
def task_figures_time(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: tuple[Path, Path, Path, Path] = (
        FIG_ROC_AUC_CLASSICAL,
        FIG_ROC_AUC_TRAINED,
        FIG_PR_AUC_CLASSICAL,
        FIG_PR_AUC_TRAINED,
    ),
) -> None:
    """Generate yearly performance figures split by model family.

    Args:
        depends_on: Mapping of required input paths for the task.
        produces: Output paths for the yearly ROC-AUC and PR-AUC figures.

    Returns:
        None.
    """
    df = pd.read_csv(depends_on["table"])

    required = {"year", "model", "roc_auc", "pr_auc"}
    missing = required.difference(df.columns)
    if missing:
        msg = f"table_metrics_by_year.csv missing required columns: {sorted(missing)}"
        raise ValueError(msg)

    (
        fig_roc_classical,
        fig_roc_trained,
        fig_pr_classical,
        fig_pr_trained,
    ) = produces

    plot_roc_auc_by_year_classical(
        df,
        out_path=fig_roc_classical,
        crisis_windows=CRISIS_WINDOWS,
    )
    plot_roc_auc_by_year_trained(
        df,
        out_path=fig_roc_trained,
        crisis_windows=CRISIS_WINDOWS,
    )
    plot_pr_auc_by_year_classical(
        df,
        out_path=fig_pr_classical,
        crisis_windows=CRISIS_WINDOWS,
    )
    plot_pr_auc_by_year_trained(
        df,
        out_path=fig_pr_trained,
        crisis_windows=CRISIS_WINDOWS,
    )
