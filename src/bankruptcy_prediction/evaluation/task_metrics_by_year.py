from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import (
    BLD_METRICS,
    BLD_TABLES,
    PRED_PATHS_BY_MODEL,
    PREDICTION_SCORE_COLS,
    TARGET_COL,
    YEAR_COL,
)
from bankruptcy_prediction.evaluation.yearly_metrics_functions import (
    compute_metrics_by_year,
)

OUT_METRICS_BY_YEAR: Path = BLD_METRICS / "metrics_by_year.csv"
OUT_TABLE_BY_YEAR: Path = BLD_TABLES / "table_metrics_by_year.csv"

DEPENDS_ON: dict[str, Path] = PRED_PATHS_BY_MODEL


@pytask.task
def task_metrics_by_year(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: tuple[Path, Path] = (OUT_METRICS_BY_YEAR, OUT_TABLE_BY_YEAR),
) -> None:
    """Compute model performance metrics by year for all models.

    The task reads each model's prediction file and computes yearly metrics using
    the shared evaluation function. Results are written to both `bld/metrics/`
    and `bld/tables/`.

    Args:
        depends_on: Mapping from model name to prediction parquet path.
        produces: Output paths for the yearly metrics CSV and a copy in tables.

    Raises:
        ValueError: If required columns are missing from a prediction file.

    """
    frames: list[pd.DataFrame] = []

    for model_name, pred_path in depends_on.items():
        df = pd.read_parquet(pred_path)

        if TARGET_COL not in df.columns:
            msg = f"Missing required column '{TARGET_COL}' in {pred_path}."
            raise ValueError(msg)

        if YEAR_COL not in df.columns:
            msg = f"Missing required column '{YEAR_COL}' in {pred_path}."
            raise ValueError(msg)

        score_col = PREDICTION_SCORE_COLS[model_name]
        if score_col not in df.columns:
            msg = f"Missing required score column '{score_col}' in {pred_path}."
            raise ValueError(msg)

        frames.append(
            compute_metrics_by_year(
                df=df,
                model_name=model_name,
                score_col=score_col,
                year_col=YEAR_COL,
                target_col=TARGET_COL,
            )
        )

    out = pd.concat(frames, ignore_index=True)

    metrics_path, table_path = produces
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)

    out.to_csv(metrics_path, index=False)
    out.to_csv(table_path, index=False)
