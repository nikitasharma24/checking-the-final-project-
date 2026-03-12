from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import pytask

from bankruptcy_prediction import config
from bankruptcy_prediction.models import neural_network_functions
from bankruptcy_prediction.models.neural_network_functions import (
    fit_neural_network_model,
    predict_neural_network_probability,
)

MODEL_BASE: Path = config.BLD_MODEL_BASE

PRED_NN: Path = config.BLD_PREDICTIONS / "pred_neural_network.parquet"
MODEL_NN: Path = config.BLD_MODELS / "neural_network_model.pkl"
SCALER_NN: Path = config.BLD_MODELS / "neural_network_scaler.pkl"
NN_REPORT: Path = config.BLD_META / "neural_network_report.json"

DEPENDS_ON: dict[str, Path] = {
    "data": MODEL_BASE,
    "code_task": Path(__file__),
    "code_config": Path(config.__file__),
    "code_module": Path(neural_network_functions.__file__),
}

PRODUCES: dict[str, Path] = {
    "predictions": PRED_NN,
    "model": MODEL_NN,
    "scaler": SCALER_NN,
    "report": NN_REPORT,
}


@pytask.task
def task_neural_network(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Train neural network model and write predictions and artifacts."""
    df = pd.read_parquet(depends_on["data"])

    artifacts = fit_neural_network_model(
        df,
        year_col=config.YEAR_COL,
        target_col=config.TARGET_COL,
        feature_cols=list(config.NEURAL_NETWORK_FEATURES),
        train_start=config.TRAIN_START_YEAR,
        train_end=config.TRAIN_END_YEAR,
        test_start=config.TEST_START_YEAR,
        test_end=config.TEST_END_YEAR,
        seed=config.SEED,
        hidden_layer_sizes=(16, 8),
        alpha=1e-4,
        max_iter=300,
        early_stopping=True,
    )

    prob = predict_neural_network_probability(
        df,
        artifacts=artifacts,
        feature_cols=list(config.NEURAL_NETWORK_FEATURES),
    )

    out = df[["gvkey", config.YEAR_COL, config.TARGET_COL]].copy()
    out[config.NEURAL_NETWORK_OUTPUT_COLS[0]] = prob
    out[config.NEURAL_NETWORK_OUTPUT_COLS[1]] = out[
        config.NEURAL_NETWORK_OUTPUT_COLS[0]
    ]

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
