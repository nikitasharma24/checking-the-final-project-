from __future__ import annotations

import math

import numpy as np
import pandas as pd

from bankruptcy_prediction.evaluation.evaluation_functions import (
    _as_float_series,
    _as_int_series,
    _confusion_at_top_share,
    _recall_at_top_share,
    _threshold_for_top_share,
    _top_share_key,
    evaluate_model,
)

FLOAT_ONE_POINT_FIVE = 1.5
THRESHOLD_EXPECTED = 0.8

ZERO_FLOAT = 0.0
ONE_FLOAT = 1.0
HALF_FLOAT = 0.5

ZERO_INT = 0
ONE_INT = 1
TWO_INT = 2
FOUR_INT = 4

FOUR_FLOAT = 4.0
TWO_FLOAT = 2.0

TOP_SHARES_HALF: tuple[float, ...] = (HALF_FLOAT,)


def test_as_float_series_coerces_invalid_values() -> None:
    sr = pd.Series(["1.5", "bad", None])

    result = _as_float_series(sr)

    assert result.iloc[0] == FLOAT_ONE_POINT_FIVE
    assert math.isnan(result.iloc[1])
    assert math.isnan(result.iloc[2])


def test_as_int_series_coerces_invalid_values() -> None:
    sr = pd.Series(["1", "bad", None])

    result = _as_int_series(sr)

    assert str(result.dtype) == "Int64"
    assert result.iloc[0] == ONE_INT
    assert pd.isna(result.iloc[1])
    assert pd.isna(result.iloc[2])


def test_top_share_key_returns_expected_suffix() -> None:
    result = _top_share_key(HALF_FLOAT)

    assert result == "top_50pct"


def test_threshold_for_top_share_returns_inf_for_empty_input() -> None:
    scores = np.array([], dtype=float)

    result = _threshold_for_top_share(scores, HALF_FLOAT)

    assert math.isinf(result)


def test_threshold_for_top_share_returns_expected_cutoff() -> None:
    scores = np.array([0.9, 0.8, 0.2, 0.1], dtype=float)

    result = _threshold_for_top_share(scores, HALF_FLOAT)

    assert result == THRESHOLD_EXPECTED


def test_recall_at_top_share_returns_zero_for_no_positives() -> None:
    y_true = np.array([0, 0, 0, 0], dtype=int)
    y_score = np.array([0.9, 0.8, 0.2, 0.1], dtype=float)

    result = _recall_at_top_share(y_true, y_score, HALF_FLOAT)

    assert result == ZERO_FLOAT


def test_recall_at_top_share_returns_expected_value() -> None:
    y_true = np.array([1, 0, 1, 0], dtype=int)
    y_score = np.array([0.9, 0.8, 0.1, 0.2], dtype=float)

    result = _recall_at_top_share(y_true, y_score, HALF_FLOAT)

    assert result == HALF_FLOAT


def test_confusion_at_top_share_returns_nan_for_empty_input() -> None:
    y_true = np.array([], dtype=int)
    y_score = np.array([], dtype=float)

    result = _confusion_at_top_share(y_true, y_score, HALF_FLOAT)

    assert math.isnan(result["tn"])
    assert math.isnan(result["fp"])
    assert math.isnan(result["fn"])
    assert math.isnan(result["tp"])


def test_confusion_at_top_share_returns_expected_counts() -> None:
    y_true = np.array([1, 0, 1, 0], dtype=int)
    y_score = np.array([0.9, 0.8, 0.1, 0.2], dtype=float)

    result = _confusion_at_top_share(y_true, y_score, HALF_FLOAT)

    assert result["tp"] == ONE_FLOAT
    assert result["fn"] == ONE_FLOAT
    assert result["tn"] == ONE_FLOAT
    assert result["fp"] == ONE_FLOAT


def test_evaluate_model_empty_inputs_returns_nan_auc_and_zero_recalls() -> None:
    y_true = pd.Series([], dtype="Int64")
    y_score = pd.Series([], dtype="Float64")

    out = evaluate_model(y_true, y_score, top_shares=(0.01, 0.05))

    assert out["n_used"] == ZERO_INT
    assert math.isnan(out["roc_auc"])
    assert math.isnan(out["pr_auc"])
    assert out["recall_top_1pct"] == ZERO_FLOAT
    assert out["recall_top_5pct"] == ZERO_FLOAT

    conf_1 = out["confusion_top_1pct"]
    conf_5 = out["confusion_top_5pct"]

    assert math.isnan(conf_1["tn"])
    assert math.isnan(conf_1["fp"])
    assert math.isnan(conf_1["fn"])
    assert math.isnan(conf_1["tp"])

    assert math.isnan(conf_5["tn"])
    assert math.isnan(conf_5["fp"])
    assert math.isnan(conf_5["fn"])
    assert math.isnan(conf_5["tp"])


def test_evaluate_model_single_class_returns_nan_auc() -> None:
    y_true = pd.Series([0, 0, 0, 0], dtype="Int64")
    y_score = pd.Series([0.1, 0.2, 0.3, 0.4], dtype="Float64")

    out = evaluate_model(y_true, y_score, top_shares=TOP_SHARES_HALF)

    assert out["n_used"] == FOUR_INT
    assert math.isnan(out["roc_auc"])
    assert math.isnan(out["pr_auc"])
    assert ZERO_FLOAT <= out["recall_top_50pct"] <= ONE_FLOAT

    conf = out["confusion_top_50pct"]
    assert conf["tp"] == ZERO_FLOAT
    assert conf["fn"] == ZERO_FLOAT
    assert conf["tn"] + conf["fp"] == FOUR_FLOAT


def test_evaluate_model_filters_missing_values() -> None:
    y_true = pd.Series([1, 0, pd.NA, 1], dtype="Int64")
    y_score = pd.Series([0.9, pd.NA, 0.2, 0.1], dtype="Float64")

    out = evaluate_model(y_true, y_score, top_shares=TOP_SHARES_HALF)

    assert out["n_used"] == TWO_INT


def test_evaluate_model_recall_and_confusion_are_consistent() -> None:
    y_true = pd.Series([1, 0, 1, 0], dtype="Int64")
    y_score = pd.Series([0.9, 0.8, 0.1, 0.2], dtype="Float64")

    out = evaluate_model(y_true, y_score, top_shares=TOP_SHARES_HALF)

    assert out["n_used"] == FOUR_INT
    assert ZERO_FLOAT <= out["roc_auc"] <= ONE_FLOAT
    assert ZERO_FLOAT <= out["pr_auc"] <= ONE_FLOAT

    recall = out["recall_top_50pct"]
    conf = out["confusion_top_50pct"]

    assert recall == HALF_FLOAT
    assert conf["tp"] == ONE_FLOAT
    assert conf["fn"] == ONE_FLOAT
    assert conf["tp"] + conf["fn"] == TWO_FLOAT
    assert conf["tn"] + conf["fp"] == TWO_FLOAT
