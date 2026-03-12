from __future__ import annotations

import pandas as pd
import pytest

from bankruptcy_prediction.data_management.ratios_functions import (
    _build_coverage_report,
    _to_float,
    compute_market_equity,
    compute_ratios,
    safe_divide,
)

EXPECTED_ONE = 1
EXPECTED_TWO = 2
EXPECTED_FLOAT_ONE_POINT_FIVE = 1.5
EXPECTED_FIVE = 5.0
EXPECTED_MKVALT = 100.0
EXPECTED_FALLBACK_MKVALT = 200.0
EXPECTED_HALF = 0.5

AT_ZERO = 0.0
AT_NEGATIVE = -5.0
LT_VALUE = 60.0
ACT_VALUE = 50.0
LCT_VALUE = 20.0
RE_VALUE = 10.0
EBIT_VALUE = 8.0
SALE_VALUE = 120.0
NI_VALUE = 5.0
NEGATIVE_NI_FIRST = -5.0
NEGATIVE_NI_SECOND = -3.0
POSITIVE_NI_FIRST = 5.0
MKVALT_VALUE = 200.0
OANCF_VALUE = 12.0

EXPECTED_WC_TA = 0.30
EXPECTED_RE_TA = 0.10
EXPECTED_EBIT_TA = 0.08
EXPECTED_SALE_TA = 1.20
EXPECTED_TL_TA = 0.60
EXPECTED_CA_CL = 2.50
EXPECTED_ROA = 0.05
EXPECTED_FUTL = 0.20
EXPECTED_CL_CA = 0.40
EXPECTED_OENEG = 0.0
EXPECTED_INTWO = 1.0


def test_to_float_coerces_invalid_values_to_na() -> None:
    sr = pd.Series(["1.5", "bad", None])

    result = _to_float(sr)

    assert str(result.dtype) == "Float64"
    assert result.iloc[0] == EXPECTED_FLOAT_ONE_POINT_FIVE
    assert pd.isna(result.iloc[1])
    assert pd.isna(result.iloc[2])


def test_safe_divide_returns_na_for_nonpositive_denominator() -> None:
    numerator = pd.Series([10.0, 10.0, 10.0], dtype="Float64")
    denominator = pd.Series([2.0, 0.0, -1.0], dtype="Float64")

    result = safe_divide(numerator, denominator)

    assert result.iloc[0] == EXPECTED_FIVE
    assert pd.isna(result.iloc[1])
    assert pd.isna(result.iloc[2])


def test_compute_market_equity_uses_mkvalt_when_available() -> None:
    df = pd.DataFrame(
        {
            "mkvalt": [EXPECTED_MKVALT],
            "csho": [10.0],
            "prcc_f": [20.0],
        }
    )

    result = compute_market_equity(df)

    assert result.iloc[0] == EXPECTED_MKVALT


def test_compute_market_equity_falls_back_to_csho_times_prcc_f() -> None:
    df = pd.DataFrame(
        {
            "mkvalt": [pd.NA],
            "csho": [10.0],
            "prcc_f": [20.0],
        }
    )

    result = compute_market_equity(df)

    assert result.iloc[0] == EXPECTED_FALLBACK_MKVALT


def test_compute_market_equity_returns_na_without_inputs() -> None:
    df = pd.DataFrame({"gvkey": ["001"]})

    result = compute_market_equity(df)

    assert pd.isna(result.iloc[0])


def test_build_coverage_report_counts_missing_by_feature() -> None:
    df = pd.DataFrame(
        {
            "a": pd.Series([1.0, pd.NA], dtype="Float64"),
            "b": pd.Series([pd.NA, pd.NA], dtype="Float64"),
        }
    )

    report = _build_coverage_report(df, ["a", "b"])

    assert report["a"]["n_missing"] == EXPECTED_ONE
    assert report["a"]["share_missing"] == EXPECTED_HALF
    assert report["b"]["n_missing"] == EXPECTED_TWO
    assert report["b"]["share_missing"] == 1.0


def test_compute_ratios_raises_for_missing_required_columns() -> None:
    df = pd.DataFrame({"gvkey": ["001"], "fyear": [2000], "at": [10.0]})

    with pytest.raises(ValueError, match="Missing required columns"):
        compute_ratios(df)


def test_compute_ratios_sets_na_for_ratios_with_nonpositive_at() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001", "002"],
            "fyear": [2000, 2000],
            "at": [AT_ZERO, AT_NEGATIVE],
            "lt": [EXPECTED_ONE, EXPECTED_ONE],
            "act": [EXPECTED_TWO, EXPECTED_TWO],
            "lct": [EXPECTED_ONE, EXPECTED_ONE],
            "re": [EXPECTED_ONE, EXPECTED_ONE],
            "ebit": [EXPECTED_ONE, EXPECTED_ONE],
            "sale": [EXPECTED_ONE, EXPECTED_ONE],
            "ni": [EXPECTED_ONE, EXPECTED_ONE],
            "mkvalt": [10.0, 10.0],
        }
    )

    out, _ = compute_ratios(df)

    assert out["wc_ta"].isna().all()
    assert out["re_ta"].isna().all()
    assert out["ebit_ta"].isna().all()
    assert out["sale_ta"].isna().all()
    assert out["roa"].isna().all()


def test_compute_ratios_computes_base_ratios_correctly() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001"],
            "fyear": [2000],
            "at": [100.0],
            "lt": [LT_VALUE],
            "act": [ACT_VALUE],
            "lct": [LCT_VALUE],
            "re": [RE_VALUE],
            "ebit": [EBIT_VALUE],
            "sale": [SALE_VALUE],
            "ni": [NI_VALUE],
            "mkvalt": [MKVALT_VALUE],
            "oancf": [OANCF_VALUE],
        }
    )

    out, _ = compute_ratios(df)

    assert out.loc[0, "wc_ta"] == pytest.approx(EXPECTED_WC_TA)
    assert out.loc[0, "re_ta"] == pytest.approx(EXPECTED_RE_TA)
    assert out.loc[0, "ebit_ta"] == pytest.approx(EXPECTED_EBIT_TA)
    assert out.loc[0, "sale_ta"] == pytest.approx(EXPECTED_SALE_TA)
    assert out.loc[0, "tl_ta"] == pytest.approx(EXPECTED_TL_TA)
    assert out.loc[0, "ca_cl"] == pytest.approx(EXPECTED_CA_CL)
    assert out.loc[0, "roa"] == pytest.approx(EXPECTED_ROA)
    assert out.loc[0, "mve"] == pytest.approx(MKVALT_VALUE)
    assert out.loc[0, "mve_tl"] == pytest.approx(MKVALT_VALUE / LT_VALUE)
    assert out.loc[0, "futl"] == pytest.approx(EXPECTED_FUTL)
    assert out.loc[0, "cl_ca"] == pytest.approx(EXPECTED_CL_CA)
    assert out.loc[0, "oeneg"] == pytest.approx(EXPECTED_OENEG)


def test_compute_ratios_computes_intwo_for_two_consecutive_losses() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001", "001"],
            "fyear": [2000, 2001],
            "at": [100.0, 100.0],
            "lt": [LT_VALUE, LT_VALUE],
            "act": [ACT_VALUE, ACT_VALUE],
            "lct": [LCT_VALUE, LCT_VALUE],
            "re": [RE_VALUE, RE_VALUE],
            "ebit": [EBIT_VALUE, EBIT_VALUE],
            "sale": [SALE_VALUE, SALE_VALUE],
            "ni": [NEGATIVE_NI_FIRST, NEGATIVE_NI_SECOND],
            "mkvalt": [MKVALT_VALUE, MKVALT_VALUE],
            "oancf": [OANCF_VALUE, OANCF_VALUE],
        }
    )

    out, _ = compute_ratios(df)

    assert pd.isna(out.loc[0, "intwo"]) or out.loc[0, "intwo"] == EXPECTED_OENEG
    assert out.loc[1, "intwo"] == pytest.approx(EXPECTED_INTWO)


def test_compute_ratios_computes_chin_correctly() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001", "001"],
            "fyear": [2000, 2001],
            "at": [100.0, 100.0],
            "lt": [LT_VALUE, LT_VALUE],
            "act": [ACT_VALUE, ACT_VALUE],
            "lct": [LCT_VALUE, LCT_VALUE],
            "re": [RE_VALUE, RE_VALUE],
            "ebit": [EBIT_VALUE, EBIT_VALUE],
            "sale": [SALE_VALUE, SALE_VALUE],
            "ni": [POSITIVE_NI_FIRST, NEGATIVE_NI_SECOND],
            "mkvalt": [MKVALT_VALUE, MKVALT_VALUE],
            "oancf": [OANCF_VALUE, OANCF_VALUE],
        }
    )

    out, _ = compute_ratios(df)

    expected = (NEGATIVE_NI_SECOND - POSITIVE_NI_FIRST) / (
        abs(NEGATIVE_NI_SECOND) + abs(POSITIVE_NI_FIRST)
    )
    assert out.loc[1, "chin"] == pytest.approx(expected)


def test_compute_ratios_returns_expected_report_keys() -> None:
    df = pd.DataFrame(
        {
            "gvkey": ["001"],
            "fyear": [2000],
            "at": [100.0],
            "lt": [LT_VALUE],
            "act": [ACT_VALUE],
            "lct": [LCT_VALUE],
            "re": [RE_VALUE],
            "ebit": [EBIT_VALUE],
            "sale": [SALE_VALUE],
            "ni": [NI_VALUE],
            "mkvalt": [MKVALT_VALUE],
            "oancf": [OANCF_VALUE],
        }
    )

    _, report = compute_ratios(df)

    assert report["n_rows"] == EXPECTED_ONE
    assert "feature_columns" in report
    assert "feature_coverage" in report
    assert report["safe_division_rule"] == "denominator must be > 0; otherwise NA"
