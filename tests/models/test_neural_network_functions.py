from __future__ import annotations

import warnings

import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from bankruptcy_prediction.models.neural_network_functions import (
    fit_neural_network_model,
    predict_neural_network_probability,
)

TRAIN_YEAR = 2000
TEST_YEAR = 2001
SEED = 12345
ALPHA = 1e-4
MAX_ITER = 50


def test_fit_neural_network_model_missing_columns_raises() -> None:
    df = pd.DataFrame({"fyear": [TRAIN_YEAR], "failure": [0]})

    with pytest.raises(ValueError, match="Missing required columns"):
        fit_neural_network_model(
            df,
            year_col="fyear",
            target_col="failure",
            feature_cols=["x1", "x2"],
            train_start=TRAIN_YEAR,
            train_end=TRAIN_YEAR,
            test_start=TEST_YEAR,
            test_end=TEST_YEAR,
            seed=SEED,
            hidden_layer_sizes=(2,),
            alpha=ALPHA,
            max_iter=MAX_ITER,
            early_stopping=False,
        )


def test_predict_returns_na_for_nonfinite_rows() -> None:
    df = pd.DataFrame(
        {
            "fyear": [TRAIN_YEAR, TRAIN_YEAR, TEST_YEAR, TEST_YEAR],
            "failure": [0, 1, 0, 1],
            "x1": [0.0, 1.0, pd.NA, 2.0],
            "x2": [1.0, 0.0, 1.0, pd.NA],
        }
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)

        artifacts = fit_neural_network_model(
            df,
            year_col="fyear",
            target_col="failure",
            feature_cols=["x1", "x2"],
            train_start=TRAIN_YEAR,
            train_end=TRAIN_YEAR,
            test_start=TEST_YEAR,
            test_end=TEST_YEAR,
            seed=SEED,
            hidden_layer_sizes=(2,),
            alpha=ALPHA,
            max_iter=MAX_ITER,
            early_stopping=False,
        )

    prob = predict_neural_network_probability(
        df,
        artifacts=artifacts,
        feature_cols=["x1", "x2"],
    )

    assert prob.dtype.name == "Float64"
    assert pd.isna(prob.loc[2])
    assert pd.isna(prob.loc[3])

    ok_vals = prob.dropna()
    assert ((ok_vals >= 0.0) & (ok_vals <= 1.0)).all()


def test_fit_report_has_expected_keys() -> None:
    df = pd.DataFrame(
        {
            "fyear": [TRAIN_YEAR, TRAIN_YEAR, TRAIN_YEAR, TRAIN_YEAR],
            "failure": [0, 0, 1, 1],
            "x1": [0.0, 0.1, 1.0, 1.1],
            "x2": [1.0, 0.9, 0.0, 0.1],
        }
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)

        artifacts = fit_neural_network_model(
            df,
            year_col="fyear",
            target_col="failure",
            feature_cols=["x1", "x2"],
            train_start=TRAIN_YEAR,
            train_end=TRAIN_YEAR,
            test_start=TEST_YEAR,
            test_end=TEST_YEAR,
            seed=SEED,
            hidden_layer_sizes=(2,),
            alpha=ALPHA,
            max_iter=MAX_ITER,
            early_stopping=False,
        )

    report = artifacts.report

    for key in [
        "n_total",
        "n_train",
        "train_years",
        "test_years",
        "features",
        "alpha",
        "max_iter",
    ]:
        assert key in report

    assert report["train_years"] == [TRAIN_YEAR, TRAIN_YEAR]
    assert report["test_years"] == [TEST_YEAR, TEST_YEAR]
    assert report["features"] == ["x1", "x2"]
