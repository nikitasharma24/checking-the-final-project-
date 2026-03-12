from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytask

from bankruptcy_prediction import config
from bankruptcy_prediction.models import logit_functions
from bankruptcy_prediction.models.logit_functions import train_and_score_logit

MODEL_BASE: Path = config.BLD_MODEL_BASE

PRED_LOGIT: Path = config.BLD_PREDICTIONS / "pred_logit.parquet"
LOGIT_REPORT: Path = config.BLD_META / "logit_report.json"
LOGIT_MODEL: Path = config.BLD_MODELS / "logit_model.pkl"
LOGIT_SCALER: Path = config.BLD_MODELS / "logit_scaler.pkl"

DEPENDS_ON: dict[str, Path] = {
    "data": MODEL_BASE,
    "code_task": Path(__file__),
    "code_config": Path(config.__file__),
    "code_module": Path(logit_functions.__file__),
}

PRODUCES: dict[str, Path] = {
    "predictions": PRED_LOGIT,
    "report": LOGIT_REPORT,
    "model": LOGIT_MODEL,
    "scaler": LOGIT_SCALER,
}


@pytask.task
def task_logit(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Train logit model and write predictions and artifacts."""
    df = pd.read_parquet(depends_on["data"])

    df_out, scaler, model, report = train_and_score_logit(
        df=df,
        year_col=config.YEAR_COL,
        target_col=config.TARGET_COL,
        feature_cols=list(config.LOGIT_FEATURES),
        train_start=config.TRAIN_START_YEAR,
        train_end=config.TRAIN_END_YEAR,
        test_start=config.TEST_START_YEAR,
        test_end=config.TEST_END_YEAR,
        seed=config.SEED,
        use_class_weights=True,
    )

    pred_path = produces["predictions"]
    report_path = produces["report"]
    model_path = produces["model"]
    scaler_path = produces["scaler"]

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    keep_cols = ["gvkey", config.YEAR_COL, config.TARGET_COL, *config.LOGIT_OUTPUT_COLS]
    df_out[keep_cols].to_parquet(pred_path, index=False)

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
