from __future__ import annotations

import pandas as pd
import pytest

from bankruptcy_prediction.data_management.validation_functions import (
    _count_missing,
    _count_nonpositive,
    _missing_columns,
    _safe_datetime_series,
    validate_compustat,
)

EXPECTED_ONE = 1
EXPECTED_TWO = 2
EXPECTED_YEAR_MIN = 2020
EXPECTED_YEAR_MAX = 2021


def _base_validated_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gvkey": ["1", "2"],
            "fyear": [2020, 2021],
            "datadate": ["2020-12-31", "2021-12-31"],
            "sic": [2000, 3000],
            "indfmt": ["INDL", "INDL"],
            "datafmt": ["STD", "STD"],
            "consol": ["C", "C"],
            "curcd": ["USD", "USD"],
            "costat": ["A", "I"],
            "at": [100.0, 120.0],
            "dlrsn": [pd.NA, 2],
            "dldte": [pd.NA, "2022-03-01"],
            "act": [50.0, 60.0],
            "lct": [25.0, 30.0],
            "re": [10.0, 11.0],
            "ebit": [8.0, 9.0],
            "sale": [200.0, 210.0],
            "lt": [40.0, 50.0],
            "mkvalt": [150.0, 160.0],
            "prcc_f": [10.0, 11.0],
            "csho": [15.0, 16.0],
            "ni": [5.0, 6.0],
            "oancf": [7.0, 8.0],
            "xint": [1.0, 1.2],
        }
    )


def test_missing_columns_returns_missing_required_columns() -> None:
    df = pd.DataFrame({"gvkey": [1]})

    result = _missing_columns(df, ("gvkey", "fyear", "datadate"))

    assert result == ["fyear", "datadate"]


def test_count_missing_counts_na_values() -> None:
    df = pd.DataFrame({"col": [1, pd.NA, None, 4]})

    assert _count_missing(df, "col") == EXPECTED_TWO


def test_count_nonpositive_counts_zero_and_negative_values() -> None:
    df = pd.DataFrame({"col": [1.0, 0.0, -2.0, pd.NA]})

    assert _count_nonpositive(df, "col") == EXPECTED_TWO


def test_safe_datetime_series_returns_empty_series_if_column_missing() -> None:
    df = pd.DataFrame({"other": [1, 2]})

    result = _safe_datetime_series(df, "datadate")

    assert pd.api.types.is_datetime64_any_dtype(result)
    assert len(result) == 0


def test_safe_datetime_series_parses_existing_column() -> None:
    df = pd.DataFrame({"datadate": ["2020-12-31", "bad"]})

    result = _safe_datetime_series(df, "datadate")

    assert pd.api.types.is_datetime64_any_dtype(result)
    assert result.notna().sum() == EXPECTED_ONE
    assert result.isna().sum() == EXPECTED_ONE


def test_validate_compustat_raises_if_required_base_columns_missing() -> None:
    df = pd.DataFrame({"gvkey": ["1"], "fyear": [2020]})

    with pytest.raises(ValueError, match="Missing required base columns"):
        validate_compustat(df)


def test_validate_compustat_raises_if_duplicate_gvkey_fyear_exists() -> None:
    df = _base_validated_df()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate"):
        validate_compustat(df)


def test_validate_compustat_returns_input_dataframe_unchanged() -> None:
    df = _base_validated_df()

    result_df, _ = validate_compustat(df)

    assert result_df.equals(df)


def test_validate_compustat_reports_basic_shape_information() -> None:
    df = _base_validated_df()

    _, report = validate_compustat(df)

    assert report["n_rows"] == EXPECTED_TWO
    assert report["n_cols"] == df.shape[1]
    assert report["n_duplicate_gvkey_fyear"] == 0
    assert report["fyear_min"] == EXPECTED_YEAR_MIN
    assert report["fyear_max"] == EXPECTED_YEAR_MAX
    assert report["n_firms"] == EXPECTED_TWO


def test_validate_compustat_reports_missing_columns_by_group() -> None:
    df = _base_validated_df()

    _, report = validate_compustat(df)

    assert "label" in report["missing_columns_by_group"]
    assert "altman_inputs" in report["missing_columns_by_group"]
    assert "zmijewski_inputs" in report["missing_columns_by_group"]
    assert "ohlson_core_inputs" in report["missing_columns_by_group"]


def test_validate_compustat_reports_missingness_and_nonpositive_counts() -> None:
    df = _base_validated_df()
    df.loc[0, "at"] = pd.NA
    df.loc[1, "lt"] = 0.0

    _, report = validate_compustat(df)

    assert report["missingness_counts"]["at"] == EXPECTED_ONE
    assert report["nonpositive_counts"]["lt"] == EXPECTED_ONE


def test_validate_compustat_reports_missing_parsed_dates() -> None:
    df = _base_validated_df()
    df.loc[0, "datadate"] = "bad_date"
    df.loc[1, "dldte"] = "bad_date"

    _, report = validate_compustat(df)

    assert report["n_missing_datadate_after_parse"] == EXPECTED_ONE
    assert report["n_missing_dldte_after_parse"] == EXPECTED_TWO


def test_validate_compustat_reports_dldte_before_datadate() -> None:
    df = _base_validated_df()
    df.loc[1, "dldte"] = "2021-01-01"

    _, report = validate_compustat(df)

    assert report["n_dldte_before_datadate"] == EXPECTED_ONE


def test_validate_compustat_reports_top_dlrsn_values() -> None:
    df = _base_validated_df()
    df["dlrsn"] = [2, 3]

    _, report = validate_compustat(df)

    assert report["dlrsn_top_values"] == {"2": 1, "3": 1}
