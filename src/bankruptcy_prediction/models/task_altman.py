from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction import config
from bankruptcy_prediction.models import altman_functions
from bankruptcy_prediction.models.altman_functions import add_altman_scores

MODEL_BASE: Path = config.BLD_MODEL_BASE

PRED_ALT: Path = config.BLD_PREDICTIONS / "pred_altman.parquet"
ALT_REPORT: Path = config.BLD_META / "altman_report.json"

DEPENDS_ON: dict[str, Path] = {
    "data": MODEL_BASE,
    "code_task": Path(__file__),
    "code_config": Path(config.__file__),
    "code_module": Path(altman_functions.__file__),
}

PRODUCES: dict[str, Path] = {
    "predictions": PRED_ALT,
    "report": ALT_REPORT,
}


@pytask.task
def task_altman(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Compute Altman predictions and write model artifacts."""
    df = pd.read_parquet(depends_on["data"])
    df_out, report = add_altman_scores(df)

    pred_path = produces["predictions"]
    report_path = produces["report"]

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    keep_cols = ["gvkey", "fyear", config.TARGET_COL, *config.ALTMAN_OUTPUT_COLS]
    df_out[keep_cols].to_parquet(pred_path, index=False)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
