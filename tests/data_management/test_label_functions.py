from __future__ import annotations

import pandas as pd
import pytest

from bankruptcy_prediction.data_management.label_functions import (
    _build_label_report,
    _coerce_dlrsn_to_int,
    _to_datetime,
    build_failure_label,
)

EXPECTED_ONE = 1
EXPECTED_TWO = 2
EXPECTED_THREE = 3
WINDOW_DAYS_30 = 30
N_ROWS_THREE = 3


def test_to_datetime_coerces_invalid_values() -> None:
    sr = pd.Series(["2020-01-01", "not_a_date", None])

    result = _to_datetime(sr)

    assert pd.api.types.is_datetime64_any_dtype(result)
    assert result.notna().sum() == EXPECTED_ONE
    assert result.isna().sum() == EXPECTED_TWO


def test_coerce_dlrsn_to_int_converts_to_nullable_int() -> None:
    sr = pd.Series(["2", "3", "bad", None])

    result = _coerce_dlrsn_to_int(sr)

    assert str(result.dtype) == "Int64"
    assert result.iloc[0] == EXPECTED_TWO
    assert result.iloc[1] == EXPECTED_THREE
    assert pd.isna(result.iloc[2])
    assert pd.isna(result.iloc[3])


def test_build_failure_label_raises_for_missing_required_columns() -> None:
    df = pd.DataFrame({"gvkey": ["001"], "fyear": [2000]})

    with pytest.raises(ValueError, match="Missing required columns"):
        build_failure_label(df)


def test_build_failure_label_labels_failure_within_window() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001"],
            "fyear": [2000],
            "datadate": ["2000-12-31"],
            "dlrsn": [EXPECTED_TWO],
            "dldte": ["2001-01-15"],
        }
    )

    out, report = build_failure_label(df, window_days=WINDOW_DAYS_30)

    assert out.loc[0, "failure"] == EXPECTED_ONE
    assert report["n_failure_labeled"] == EXPECTED_ONE
    assert report["failure_rate"] == 1.0


def test_build_failure_label_excludes_deletion_outside_window() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001"],
            "fyear": [2000],
            "datadate": ["2000-12-31"],
            "dlrsn": [EXPECTED_TWO],
            "dldte": ["2001-03-15"],
        }
    )

    out, report = build_failure_label(df, window_days=WINDOW_DAYS_30)

    assert out.loc[0, "failure"] == 0
    assert report["n_failure_labeled"] == 0


def test_build_failure_label_excludes_deletion_on_or_before_datadate() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001", "002"],
            "fyear": [2000, 2000],
            "datadate": ["2000-12-31", "2000-12-31"],
            "dlrsn": [EXPECTED_TWO, EXPECTED_THREE],
            "dldte": ["2000-12-31", "2000-12-30"],
        }
    )

    out, report = build_failure_label(df, window_days=365)

    assert out["failure"].tolist() == [0, 0]
    assert report["n_dldte_before_or_equal_datadate"] == EXPECTED_TWO


def test_build_failure_label_excludes_non_failure_codes() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001"],
            "fyear": [2000],
            "datadate": ["2000-12-31"],
            "dlrsn": [4],
            "dldte": ["2001-01-15"],
        }
    )

    out, report = build_failure_label(df, window_days=365)

    assert out.loc[0, "failure"] == 0
    assert report["n_failure_code_rows"] == 0


def test_build_failure_label_handles_missing_dldte() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001"],
            "fyear": [2000],
            "datadate": ["2000-12-31"],
            "dlrsn": [EXPECTED_TWO],
            "dldte": [None],
        }
    )

    out, report = build_failure_label(df, window_days=365)

    assert out.loc[0, "failure"] == 0
    assert report["n_dldte_missing"] == EXPECTED_ONE


def test_build_failure_label_returns_int64_failure_column() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001", "002"],
            "fyear": [2000, 2000],
            "datadate": ["2000-12-31", "2000-12-31"],
            "dlrsn": [EXPECTED_TWO, 4],
            "dldte": ["2001-01-10", "2001-01-10"],
        }
    )

    out, _ = build_failure_label(df, window_days=WINDOW_DAYS_30)

    assert str(out["failure"].dtype) == "Int64"
    assert out["failure"].tolist() == [EXPECTED_ONE, 0]


def test_build_label_report_summarizes_inputs_correctly() -> None:
    df_out = pd.DataFrame({"x": [1, 2, 3]})
    datadate = pd.to_datetime(pd.Series(["2020-01-01", "2020-01-01", None]))
    dldte = pd.to_datetime(pd.Series(["2020-01-10", None, "2020-01-15"]))
    is_failure_code = pd.Series([True, False, True])
    failure = pd.Series([1, 0, 0], dtype="Int64")

    report = _build_label_report(
        window_days=WINDOW_DAYS_30,
        df_out=df_out,
        is_failure_code=is_failure_code,
        failure=failure,
        datadate=datadate,
        dldte=dldte,
    )

    assert report["window_days"] == WINDOW_DAYS_30
    assert report["n_rows"] == N_ROWS_THREE
    assert report["n_failure_code_rows"] == EXPECTED_TWO
    assert report["n_failure_labeled"] == EXPECTED_ONE
    assert report["n_dldte_missing"] == EXPECTED_ONE
    assert report["n_datadate_missing"] == EXPECTED_ONE
