from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytask

from bankruptcy_prediction import config
from bankruptcy_prediction.models import probit_functions
from bankruptcy_prediction.models.probit_functions import (
    fit_probit,
    predict_probit_prob,
)

MODEL_BASE: Path = config.BLD_MODEL_BASE

PRED_PROBIT: Path = config.BLD_PREDICTIONS / "pred_probit.parquet"
PROBIT_MODEL: Path = config.BLD_MODELS / "probit_model.pkl"
PROBIT_SCALER: Path = config.BLD_MODELS / "probit_scaler.pkl"
PROBIT_REPORT: Path = config.BLD_META / "probit_report.json"

DEPENDS_ON: dict[str, Path] = {
    "data": MODEL_BASE,
    "code_task": Path(__file__),
    "code_config": Path(config.__file__),
    "code_module": Path(probit_functions.__file__),
}

PRODUCES: dict[str, Path] = {
    "predictions": PRED_PROBIT,
    "model": PROBIT_MODEL,
    "scaler": PROBIT_SCALER,
    "report": PROBIT_REPORT,
}


@pytask.task
def task_probit(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Fit probit model and write predictions and artifacts."""
    df = pd.read_parquet(depends_on["data"])

    artifacts = fit_probit(
        df,
        year_col=config.YEAR_COL,
        target_col=config.TARGET_COL,
        feature_cols=list(config.PROBIT_FEATURES),
        train_start=config.TRAIN_START_YEAR,
        train_end=config.TRAIN_END_YEAR,
        test_start=config.TEST_START_YEAR,
        test_end=config.TEST_END_YEAR,
        use_class_weights=True,
        seed=config.SEED,
    )

    prob = predict_probit_prob(
        df,
        artifacts=artifacts,
        feature_cols=list(config.PROBIT_FEATURES),
    )

    out = df[["gvkey", config.YEAR_COL, config.TARGET_COL]].copy()
    out[config.PROBIT_OUTPUT_COLS[0]] = prob
    out[config.PROBIT_OUTPUT_COLS[1]] = out[config.PROBIT_OUTPUT_COLS[0]]

    pred_path = produces["predictions"]
    model_path = produces["model"]
    scaler_path = produces["scaler"]
    report_path = produces["report"]

    pred_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    out.to_parquet(pred_path, index=False)
    joblib.dump(artifacts.model, model_path)
    joblib.dump(artifacts.scaler, scaler_path)
    report_path.write_text(
        json.dumps(artifacts.report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
