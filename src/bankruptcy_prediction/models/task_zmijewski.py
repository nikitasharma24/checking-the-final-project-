from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction import config
from bankruptcy_prediction.models import zmijewski_functions
from bankruptcy_prediction.models.zmijewski_functions import add_zmijewski_scores

MODEL_BASE: Path = config.BLD_MODEL_BASE

PRED_ZMIJ: Path = config.BLD_PREDICTIONS / "pred_zmijewski.parquet"
ZMIJ_REPORT: Path = config.BLD_META / "zmijewski_report.json"

DEPENDS_ON: dict[str, Path] = {
    "data": MODEL_BASE,
    "code_task": Path(__file__),
    "code_config": Path(config.__file__),
    "code_module": Path(zmijewski_functions.__file__),
}

PRODUCES: dict[str, Path] = {
    "predictions": PRED_ZMIJ,
    "report": ZMIJ_REPORT,
}


@pytask.task
def task_zmijewski(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Compute Zmijewski predictions and write model artifacts."""
    df = pd.read_parquet(depends_on["data"])
    df_out, report = add_zmijewski_scores(df)

    pred_path = produces["predictions"]
    report_path = produces["report"]

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    keep_cols = ["gvkey", "fyear", config.TARGET_COL, *config.ZMIJEWSKI_OUTPUT_COLS]
    df_out[keep_cols].to_parquet(pred_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
