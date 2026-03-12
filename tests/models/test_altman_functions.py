from __future__ import annotations

import pandas as pd
import pytest

from bankruptcy_prediction.models.altman_functions import add_altman_scores

LOWER_Q = 0.01
UPPER_Q = 0.99


def _toy_altman_ratio_df() -> pd.DataFrame:
    """Create a minimal valid DataFrame for Altman score tests."""
    return pd.DataFrame(
        {
            "gvkey": ["1", "2", "3"],
            "fyear": [2000, 2001, 2002],
            "wc_ta": [0.10, 0.05, 0.20],
            "re_ta": [0.02, 0.01, 0.03],
            "ebit_ta": [0.08, 0.06, 0.09],
            "mve_tl": [1.25, 0.75, 1.10],
            "sale_ta": [1.20, 0.90, 1.50],
        }
    )


def test_add_altman_scores_adds_columns_and_preserves_rows():
    df = _toy_altman_ratio_df()

    df_out, report = add_altman_scores(df)

    assert len(df_out) == len(df)
    assert "altman_z" in df_out.columns
    assert "altman_risk" in df_out.columns
    assert isinstance(report, dict)


def test_altman_risk_is_negative_z():
    df = _toy_altman_ratio_df()

    df_out, _ = add_altman_scores(df)

    pd.testing.assert_series_equal(
        df_out["altman_risk"],
        -df_out["altman_z"],
        check_names=False,
    )


def test_report_contains_expected_keys_and_values():
    df = _toy_altman_ratio_df()

    _, report = add_altman_scores(df, winsor_lower_q=LOWER_Q, winsor_upper_q=UPPER_Q)

    assert report["n_rows"] == len(df)
    assert "n_missing_altman_z" in report
    assert "share_missing_altman_z" in report
    assert report["winsorization"] == {"lower": LOWER_Q, "upper": UPPER_Q}
    assert report["inputs"] == ["wc_ta", "re_ta", "ebit_ta", "mve_tl", "sale_ta"]
    assert report["outputs"] == ["altman_z", "altman_risk"]


def test_missing_required_column_raises():
    df = _toy_altman_ratio_df().drop(columns=["wc_ta"])

    with pytest.raises(ValueError, match="Missing required columns"):
        add_altman_scores(df)
