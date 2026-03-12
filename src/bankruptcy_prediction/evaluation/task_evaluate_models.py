from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import (
    BLD_METRICS,
    BLD_TABLES,
    EVAL_TOP_SHARES,
    PRED_PATHS_BY_MODEL,
    PREDICTION_SCORE_COLS,
    TARGET_COL,
)
from bankruptcy_prediction.evaluation.evaluation_functions import evaluate_model

METRICS_JSON: Path = BLD_METRICS / "metrics_models.json"
TABLE_OUT: Path = BLD_TABLES / "table_model_performance.csv"

DEPENDS_ON: dict[str, Path] = PRED_PATHS_BY_MODEL


@pytask.task
def task_evaluate_models(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: tuple[Path, Path] = (METRICS_JSON, TABLE_OUT),
) -> None:
    """Evaluate all models using identical metrics and risk-score direction.

    This task loads each model's prediction file, selects the score column from
    config (direction aligned: higher = higher failure risk), computes evaluation
    metrics using the unified evaluator, and writes both a JSON metrics file and
    a CSV summary table.

    Args:
        depends_on: Mapping from model name to prediction parquet path.
        produces: Tuple of (metrics JSON path, table CSV path).

    Raises:
        ValueError: If required columns are missing from a prediction file.

    """
    results: dict[str, dict[str, float]] = {}

    for model_name, pred_path in depends_on.items():
        df = pd.read_parquet(pred_path)

        if TARGET_COL not in df.columns:
            msg = f"Missing required column '{TARGET_COL}' in {pred_path}."
            raise ValueError(msg)

        score_col = PREDICTION_SCORE_COLS[model_name]
        if score_col not in df.columns:
            msg = f"Missing required score column '{score_col}' in {pred_path}."
            raise ValueError(msg)

        results[model_name] = evaluate_model(
            y_true=df[TARGET_COL],
            y_score=df[score_col],
            top_shares=EVAL_TOP_SHARES,
        )

    df_table = (
        pd.DataFrame.from_dict(results, orient="index")
        .reset_index()
        .rename(columns={"index": "model"})
    )

    metrics_path, table_path = produces
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_path.write_text(json.dumps(results, indent=2))
    df_table.to_csv(table_path, index=False)
