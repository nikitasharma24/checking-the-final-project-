from __future__ import annotations

import pandas as pd
import pytest

from bankruptcy_prediction.models.logit_functions import train_and_score_logit

TRAIN_YEAR = 2000
TEST_YEAR = 2001
SEED = 123
ZERO = 0.0
ONE = 1.0

EXPECTED_TRAIN_ROWS = 2
EXPECTED_TEST_ROWS = 2


def test_train_and_score_logit_missing_columns_raises() -> None:
    df = pd.DataFrame({"fyear": [TRAIN_YEAR], "failure": [0]})

    with pytest.raises(ValueError, match="Missing required columns"):
        train_and_score_logit(
            df,
            year_col="fyear",
            target_col="failure",
            feature_cols=["wc_ta"],
            train_start=TRAIN_YEAR,
            train_end=TRAIN_YEAR,
            test_start=TEST_YEAR,
            test_end=TEST_YEAR,
            seed=SEED,
            use_class_weights=False,
        )


def test_train_and_score_logit_probability_bounds_and_na_behavior() -> None:
    df = pd.DataFrame(
        {
            "fyear": [TRAIN_YEAR, TRAIN_YEAR, TEST_YEAR, TEST_YEAR],
            "failure": [0, 1, 0, 1],
            "wc_ta": [ZERO, ONE, 0.1, pd.NA],
            "re_ta": [0.1, ZERO, 0.2, 0.3],
        }
    )

    out, _, _, report = train_and_score_logit(
        df,
        year_col="fyear",
        target_col="failure",
        feature_cols=["wc_ta", "re_ta"],
        train_start=TRAIN_YEAR,
        train_end=TRAIN_YEAR,
        test_start=TEST_YEAR,
        test_end=TEST_YEAR,
        seed=SEED,
        use_class_weights=False,
    )

    assert "logit_prob" in out.columns
    assert "logit_risk" in out.columns

    assert pd.isna(out.loc[3, "logit_prob"])
    assert pd.isna(out.loc[3, "logit_risk"])

    ok = out["logit_prob"].dropna()
    assert ((ok >= ZERO) & (ok <= ONE)).all()

    diff = (out["logit_risk"] - out["logit_prob"]).abs()
    assert float(diff.max(skipna=True)) == pytest.approx(ZERO)

    assert "counts" in report


def test_train_and_score_logit_report_contains_expected_split_counts() -> None:
    df = pd.DataFrame(
        {
            "fyear": [TRAIN_YEAR, TRAIN_YEAR, TEST_YEAR, TEST_YEAR],
            "failure": [0, 1, 0, 1],
            "wc_ta": [ZERO, ONE, 0.1, 0.2],
            "re_ta": [0.1, ZERO, 0.2, 0.3],
        }
    )

    _, _, _, report = train_and_score_logit(
        df,
        year_col="fyear",
        target_col="failure",
        feature_cols=["wc_ta", "re_ta"],
        train_start=TRAIN_YEAR,
        train_end=TRAIN_YEAR,
        test_start=TEST_YEAR,
        test_end=TEST_YEAR,
        seed=SEED,
        use_class_weights=False,
    )

    assert report["split"]["train_years"] == [TRAIN_YEAR, TRAIN_YEAR]
    assert report["split"]["test_years"] == [TEST_YEAR, TEST_YEAR]
    assert report["counts"]["n_train_used"] == EXPECTED_TRAIN_ROWS
    assert report["counts"]["n_test_available"] == EXPECTED_TEST_ROWS
