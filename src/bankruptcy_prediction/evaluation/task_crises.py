from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import (
    BLD_METRICS,
    BLD_TABLES,
    CRISIS_WINDOWS,
    EVAL_TOP_SHARES,
    PRED_PATHS_BY_MODEL,
    PREDICTION_SCORE_COLS,
    TARGET_COL,
    YEAR_COL,
)
from bankruptcy_prediction.evaluation.crises_functions import compute_metrics_by_crisis

METRICS_OUT: Path = BLD_METRICS / "metrics_by_crisis.csv"
TABLE_OUT: Path = BLD_TABLES / "table_crisis.csv"

DEPENDS_ON: dict[str, Path] = PRED_PATHS_BY_MODEL


@pytask.task
def task_crises(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: tuple[Path, Path] = (METRICS_OUT, TABLE_OUT),
) -> None:
    """Compute model performance within crisis and non-crisis periods.

    This task evaluates each model within predefined crisis windows (from config)
    and compares them to a non-crisis baseline (all years not covered by any
    crisis window). Metrics are computed using the unified evaluation function.

    Args:
        depends_on: Mapping from model name to prediction parquet path.
        produces: Output CSV paths (metrics and table).

    Raises:
        ValueError: If a prediction file is missing required columns.

    """
    all_results: list[pd.DataFrame] = []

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

        df_metrics = compute_metrics_by_crisis(
            df=df,
            model_name=model_name,
            score_col=score_col,
            year_col=YEAR_COL,
            target_col=TARGET_COL,
            crisis_windows=CRISIS_WINDOWS,
            top_shares=EVAL_TOP_SHARES,
        )

        all_results.append(df_metrics)

    final_df = pd.concat(all_results, ignore_index=True)

    metrics_path, table_path = produces
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(metrics_path, index=False)
    final_df.to_csv(table_path, index=False)
