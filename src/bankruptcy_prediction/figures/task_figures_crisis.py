from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import BLD_FIGURES, BLD_TABLES
from bankruptcy_prediction.figures import crisis_figures_functions
from bankruptcy_prediction.figures.crisis_figures_functions import (
    plot_crisis_recall_top5,
    plot_crisis_roc_auc,
)

TABLE_CRISIS: Path = BLD_TABLES / "table_crisis.csv"

FIG_ROC_AUC_BY_PERIOD: Path = BLD_FIGURES / "roc_auc_by_period.png"
FIG_RECALL_TOP5_BY_PERIOD: Path = BLD_FIGURES / "recall_top5_by_period.png"

DEPENDS_ON: dict[str, Path] = {
    "table": TABLE_CRISIS,
    "code": Path(crisis_figures_functions.__file__),
}


@pytask.task
def task_figures_crisis(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: tuple[Path, Path] = (FIG_ROC_AUC_BY_PERIOD, FIG_RECALL_TOP5_BY_PERIOD),
) -> None:
    """Generate crisis comparison figures from the crisis metrics table."""
    df = pd.read_csv(depends_on["table"])

    required = {"period", "model", "roc_auc", "recall_top_5pct"}
    missing = required.difference(df.columns)
    if missing:
        msg = f"table_crisis.csv missing required columns: {sorted(missing)}"
        raise ValueError(msg)

    fig_roc, fig_rec5 = produces
    plot_crisis_roc_auc(df, fig_roc)
    plot_crisis_recall_top5(df, fig_rec5)
