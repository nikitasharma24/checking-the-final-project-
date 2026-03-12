from __future__ import annotations

import pandas as pd
import pytest

from bankruptcy_prediction.data_management.cleaning_functions import (
    _deduplicate_firm_year,
    _enforce_positive_assets,
    _exclude_financials,
    _filter_consol,
    _filter_costat,
    _filter_currency,
    _filter_datafmt,
    _filter_indfmt,
    _missing_required_columns,
    _normalize_types,
    _restrict_fyear_window,
    _standardize_column_names,
    clean_compustat,
)

EXPECTED_ZERO = 0
EXPECTED_ONE = 1
EXPECTED_TWO = 2
EXPECTED_SEVEN = 7
AT_POSITIVE_VALUE = 10.0
LATEST_AT_VALUE = 2.0
EXPECTED_YEAR_MIN = 2005
EXPECTED_YEAR_MAX = 2020


def _base_cleaning_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "GVKEY": ["1", "2", "3"],
            "FYEAR": [2005, 2010, 2020],
            "DATADATE": ["2005-12-31", "2010-12-31", "2020-12-31"],
            "SIC": [2000, 3000, 4000],
            "INDFMT": ["indl", "INDL", "INDL"],
            "DATAFMT": ["std", "STD", "STD"],
            "CONSOL": ["c", "C", "C"],
            "CURCD": ["usd", "USD", "USD"],
            "COSTAT": ["a", "A", "I"],
            "AT": [10.0, 20.0, 30.0],
        }
    )


def test_missing_required_columns_returns_missing_names() -> None:
    df = pd.DataFrame({"gvkey": [1]})

    result = _missing_required_columns(df, ("gvkey", "fyear"))

    assert result == ["fyear"]


def test_standardize_column_names_lowercases_and_strips() -> None:
    df = pd.DataFrame(columns=[" GVKEY ", " FYEAR ", " DATADATE "])

    result = _standardize_column_names(df)

    assert list(result.columns) == ["gvkey", "fyear", "datadate"]


def test_normalize_types_parses_dates_and_normalizes_strings() -> None:
    df = pd.DataFrame(
        {
            "datadate": ["2020-12-31"],
            "dldte": ["2021-01-15"],
            "fyear": ["2020"],
            "sic": ["2000"],
            "at": ["123.4"],
            "indfmt": [" indl "],
            "datafmt": [" std "],
            "consol": [" c "],
            "curcd": [" usd "],
            "costat": [" a "],
        }
    )

    result = _normalize_types(df)

    assert str(result["fyear"].dtype) == "Int64"
    assert str(result["sic"].dtype) == "Int64"
    assert str(result["at"].dtype) == "Float64"
    assert pd.api.types.is_datetime64_any_dtype(result["datadate"])
    assert pd.api.types.is_datetime64_any_dtype(result["dldte"])
    assert result.loc[0, "indfmt"] == "INDL"
    assert result.loc[0, "datafmt"] == "STD"
    assert result.loc[0, "consol"] == "C"
    assert result.loc[0, "curcd"] == "USD"
    assert result.loc[0, "costat"] == "A"


def test_enforce_positive_assets_keeps_only_positive_at() -> None:
    df = pd.DataFrame({"at": pd.Series([10.0, 0.0, -1.0, pd.NA], dtype="Float64")})

    result = _enforce_positive_assets(df)

    assert len(result) == EXPECTED_ONE
    assert result.iloc[0]["at"] == AT_POSITIVE_VALUE


def test_restrict_fyear_window_keeps_only_locked_range() -> None:
    df = pd.DataFrame(
        {"fyear": pd.Series([1999, 2000, 2010, 2025, 2026], dtype="Int64")}
    )

    result = _restrict_fyear_window(df)

    assert result["fyear"].tolist() == [2000, 2010, 2025]


def test_filter_costat_keeps_only_a_and_i() -> None:
    df = pd.DataFrame({"costat": ["A", "I", "D"]})

    result = _filter_costat(df)

    assert result["costat"].tolist() == ["A", "I"]


def test_filter_indfmt_keeps_only_indl() -> None:
    df = pd.DataFrame({"indfmt": ["INDL", "FS", "INDL"]})

    result = _filter_indfmt(df)

    assert result["indfmt"].tolist() == ["INDL", "INDL"]


def test_filter_datafmt_keeps_only_std() -> None:
    df = pd.DataFrame({"datafmt": ["STD", "HIST", "STD"]})

    result = _filter_datafmt(df)

    assert result["datafmt"].tolist() == ["STD", "STD"]


def test_filter_consol_keeps_only_c() -> None:
    df = pd.DataFrame({"consol": ["C", "P", "C"]})

    result = _filter_consol(df)

    assert result["consol"].tolist() == ["C", "C"]


def test_filter_currency_keeps_only_usd() -> None:
    df = pd.DataFrame({"curcd": ["USD", "EUR", "USD"]})

    result = _filter_currency(df)

    assert result["curcd"].tolist() == ["USD", "USD"]


def test_exclude_financials_drops_sic_6000_and_above() -> None:
    df = pd.DataFrame({"sic": pd.Series([5999, 6000, 7000, pd.NA], dtype="Int64")})

    result = _exclude_financials(df)

    assert result["sic"].tolist() == [5999]


def test_deduplicate_firm_year_keeps_latest_datadate() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["1", "1", "2"],
            "fyear": [2020, 2020, 2021],
            "datadate": pd.to_datetime(["2020-03-31", "2020-12-31", "2021-12-31"]),
            "at": [1.0, 2.0, 3.0],
        }
    )

    result = _deduplicate_firm_year(df)

    assert len(result) == EXPECTED_TWO
    kept = result.loc[result["gvkey"] == "1", "at"].iloc[0]
    assert kept == LATEST_AT_VALUE


def test_clean_compustat_raises_if_required_columns_missing() -> None:
    df = pd.DataFrame({"gvkey": [1], "fyear": [2020]})

    with pytest.raises(ValueError, match="Missing required columns"):
        clean_compustat(df)


def test_clean_compustat_applies_scope_filters_and_deduplicates() -> None:
    df = pd.DataFrame(
        {
            "GVKEY": ["1", "2", "3", "4", "5", "6", "6"],
            "FYEAR": [2005, 2010, 2020, 2020, 2026, 2020, 2020],
            "DATADATE": [
                "2005-12-31",
                "2010-12-31",
                "2020-12-31",
                "2020-12-31",
                "2026-12-31",
                "2020-03-31",
                "2020-12-31",
            ],
            "SIC": [2000, 6500, 3000, 3000, 3000, 3000, 3000],
            "INDFMT": ["INDL", "INDL", "FS", "INDL", "INDL", "INDL", "INDL"],
            "DATAFMT": ["STD", "STD", "STD", "HIST", "STD", "STD", "STD"],
            "CONSOL": ["C", "C", "C", "C", "C", "C", "C"],
            "CURCD": ["USD", "USD", "USD", "USD", "USD", "USD", "USD"],
            "COSTAT": ["A", "A", "A", "A", "A", "A", "A"],
            "AT": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
        }
    )

    result, report = clean_compustat(df)

    assert len(result) == EXPECTED_TWO
    assert set(result["gvkey"]) == {"1", "6"}
    assert report["n_rows_start"] == EXPECTED_SEVEN
    assert report["n_duplicate_gvkey_fyear_before"] == EXPECTED_ONE
    assert report["n_duplicate_gvkey_fyear_after"] == EXPECTED_ZERO
    assert report["n_rows_final"] == EXPECTED_TWO
    assert report["n_firms"] == EXPECTED_TWO
    assert report["fyear_min"] == EXPECTED_YEAR_MIN
    assert report["fyear_max"] == EXPECTED_YEAR_MAX


def test_clean_compustat_normalizes_column_names_and_string_values() -> None:
    df = _base_cleaning_df()

    result, _ = clean_compustat(df)

    assert "gvkey" in result.columns
    assert "fyear" in result.columns
    assert "datadate" in result.columns
    assert result["indfmt"].tolist() == ["INDL", "INDL", "INDL"]
    assert result["datafmt"].tolist() == ["STD", "STD", "STD"]
    assert result["consol"].tolist() == ["C", "C", "C"]
    assert result["curcd"].tolist() == ["USD", "USD", "USD"]
    assert result["costat"].tolist() == ["A", "A", "I"]
