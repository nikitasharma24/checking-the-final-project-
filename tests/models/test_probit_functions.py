from __future__ import annotations

import warnings

import pandas as pd
import pytest
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from bankruptcy_prediction.models.probit_functions import (
    fit_probit,
    predict_probit_prob,
)

TRAIN_YEAR = 2000
TEST_YEAR = 2001
SEED = 123
ZERO = 0.0
ONE = 1.0


def test_fit_probit_missing_columns_raises() -> None:
    df = pd.DataFrame({"fyear": [TRAIN_YEAR], "failure": [0]})

    with pytest.raises(ValueError, match="Missing required columns"):
        fit_probit(
            df,
            year_col="fyear",
            target_col="failure",
            feature_cols=["wc_ta"],
            train_start=TRAIN_YEAR,
            train_end=TRAIN_YEAR,
            test_start=TEST_YEAR,
            test_end=TEST_YEAR,
            use_class_weights=False,
            seed=SEED,
        )


def test_predict_probit_prob_bounds_and_na_behavior() -> None:
    df = pd.DataFrame(
        {
            "fyear": [TRAIN_YEAR, TRAIN_YEAR, TEST_YEAR, TEST_YEAR],
            "failure": [0, 1, 0, 1],
            "wc_ta": [ZERO, ONE, 0.2, pd.NA],
            "re_ta": [0.1, ZERO, 0.3, 0.4],
        }
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PerfectSeparationWarning)
        artifacts = fit_probit(
            df,
            year_col="fyear",
            target_col="failure",
            feature_cols=["wc_ta", "re_ta"],
            train_start=TRAIN_YEAR,
            train_end=TRAIN_YEAR,
            test_start=TEST_YEAR,
            test_end=TEST_YEAR,
            use_class_weights=False,
            seed=SEED,
        )

    prob = predict_probit_prob(
        df,
        artifacts=artifacts,
        feature_cols=["wc_ta", "re_ta"],
    )

    assert prob.dtype.name == "Float64"
    assert pd.isna(prob.loc[3])

    ok = prob.dropna()
    assert ((ok >= ZERO) & (ok <= ONE)).all()


def test_fit_probit_report_contains_expected_fields() -> None:
    df = pd.DataFrame(
        {
            "fyear": [TRAIN_YEAR, TRAIN_YEAR, TEST_YEAR, TEST_YEAR],
            "failure": [0, 1, 0, 1],
            "wc_ta": [ZERO, ONE, 0.2, 0.3],
            "re_ta": [0.1, ZERO, 0.3, 0.4],
        }
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PerfectSeparationWarning)
        artifacts = fit_probit(
            df,
            year_col="fyear",
            target_col="failure",
            feature_cols=["wc_ta", "re_ta"],
            train_start=TRAIN_YEAR,
            train_end=TRAIN_YEAR,
            test_start=TEST_YEAR,
            test_end=TEST_YEAR,
            use_class_weights=False,
            seed=SEED,
        )

    assert artifacts.report["train_years"] == [TRAIN_YEAR, TRAIN_YEAR]
    assert artifacts.report["test_years"] == [TEST_YEAR, TEST_YEAR]
    assert artifacts.report["features"] == ["wc_ta", "re_ta"]
