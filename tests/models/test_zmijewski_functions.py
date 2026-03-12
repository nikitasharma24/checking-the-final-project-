from __future__ import annotations

import pandas as pd
import pytest
from scipy.stats import norm

from bankruptcy_prediction import config
from bankruptcy_prediction.models.zmijewski_functions import add_zmijewski_scores

ROA_VALUE = 0.05
TL_TA_VALUE = 0.50
CA_CL_VALUE = 2.00


def test_add_zmijewski_scores_missing_columns_raises() -> None:
    df = pd.DataFrame({"roa": [ROA_VALUE]})

    with pytest.raises(ValueError, match="Missing required columns"):
        add_zmijewski_scores(df)


def test_add_zmijewski_scores_computes_index_and_probability() -> None:
    df = pd.DataFrame(
        {
            "roa": pd.Series([ROA_VALUE], dtype="Float64"),
            "tl_ta": pd.Series([TL_TA_VALUE], dtype="Float64"),
            "ca_cl": pd.Series([CA_CL_VALUE], dtype="Float64"),
        }
    )

    out, report = add_zmijewski_scores(df)

    assert all(col in out.columns for col in config.ZMIJEWSKI_OUTPUT_COLS)

    z = float(out.loc[0, "zmijewski_z"])
    p = float(out.loc[0, "zmijewski_prob"])
    r = float(out.loc[0, "zmijewski_risk"])

    expected_z = -4.336 - 4.513 * ROA_VALUE + 5.679 * TL_TA_VALUE + 0.004 * CA_CL_VALUE
    expected_p = float(norm.cdf(expected_z))

    assert z == pytest.approx(expected_z)
    assert p == pytest.approx(expected_p)
    assert r == pytest.approx(expected_p)

    assert report["inputs"] == list(config.ZMIJEWSKI_FEATURES)
    assert report["outputs"] == list(config.ZMIJEWSKI_OUTPUT_COLS)


def test_add_zmijewski_scores_missing_input_propagates() -> None:
    df = pd.DataFrame(
        {
            "roa": pd.Series([pd.NA], dtype="Float64"),
            "tl_ta": pd.Series([TL_TA_VALUE], dtype="Float64"),
            "ca_cl": pd.Series([CA_CL_VALUE], dtype="Float64"),
        }
    )

    out, _ = add_zmijewski_scores(df)

    assert pd.isna(out.loc[0, "zmijewski_z"])
    assert pd.isna(out.loc[0, "zmijewski_prob"])
    assert pd.isna(out.loc[0, "zmijewski_risk"])
