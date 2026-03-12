from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction import config
from bankruptcy_prediction.models import ohlson_functions
from bankruptcy_prediction.models.ohlson_functions import add_ohlson_scores

MODEL_BASE: Path = config.BLD_MODEL_BASE

PRED_OHL: Path = config.BLD_PREDICTIONS / "pred_ohlson.parquet"
OHL_REPORT: Path = config.BLD_META / "ohlson_report.json"

DEPENDS_ON: dict[str, Path] = {
    "data": MODEL_BASE,
    "code_task": Path(__file__),
    "code_config": Path(config.__file__),
    "code_module": Path(ohlson_functions.__file__),
}

PRODUCES: dict[str, Path] = {
    "predictions": PRED_OHL,
    "report": OHL_REPORT,
}


@pytask.task
def task_ohlson(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Compute Ohlson O-score predictions from model_base and write artifacts.

    Args:
        depends_on: Pinned data and code dependencies.
        produces: Output artifact paths written to bld/.
    """
    df = pd.read_parquet(depends_on["data"])
    df_out, report = add_ohlson_scores(df)

    pred_path = produces["predictions"]
    report_path = produces["report"]

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    keep_cols = ["gvkey", "fyear", config.TARGET_COL, *config.OHLSON_OUTPUT_COLS]
    df_out[keep_cols].to_parquet(pred_path, index=False)
    report_path.write_text(json.dumps(report, indent=2))
