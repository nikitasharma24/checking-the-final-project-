from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bankruptcy_prediction import config
from bankruptcy_prediction.models.ohlson_functions import add_ohlson_scores

SIZE_VALUE = np.log(100.0)
TL_TA_VALUE = 0.5
WC_TA_VALUE = 0.1
CL_CA_VALUE = 0.2
OENEG_VALUE = 0.0
ROA_VALUE = 0.05
FUTL_VALUE = 0.1
INTWO_VALUE = 0.0
CHIN_VALUE = 0.2


def test_add_ohlson_scores_missing_columns_raises() -> None:
    df = pd.DataFrame({"size": [1.0]})

    with pytest.raises(ValueError, match="Missing required columns"):
        add_ohlson_scores(df)


def test_add_ohlson_scores_computes_oscore_prob_and_risk() -> None:
    df = pd.DataFrame(
        {
            "size": pd.Series([SIZE_VALUE], dtype="Float64"),
            "tl_ta": pd.Series([TL_TA_VALUE], dtype="Float64"),
            "wc_ta": pd.Series([WC_TA_VALUE], dtype="Float64"),
            "cl_ca": pd.Series([CL_CA_VALUE], dtype="Float64"),
            "oeneg": pd.Series([OENEG_VALUE], dtype="Float64"),
            "roa": pd.Series([ROA_VALUE], dtype="Float64"),
            "futl": pd.Series([FUTL_VALUE], dtype="Float64"),
            "intwo": pd.Series([INTWO_VALUE], dtype="Float64"),
            "chin": pd.Series([CHIN_VALUE], dtype="Float64"),
        }
    )

    out, report = add_ohlson_scores(df)

    assert all(col in out.columns for col in config.OHLSON_OUTPUT_COLS)

    o = float(out.loc[0, "ohlson_oscore"])
    p = float(out.loc[0, "ohlson_prob"])
    r = float(out.loc[0, "ohlson_risk"])

    expected_o = (
        -1.32
        - 0.407 * SIZE_VALUE
        + 6.03 * TL_TA_VALUE
        - 1.43 * WC_TA_VALUE
        + 0.0757 * CL_CA_VALUE
        - 1.72 * OENEG_VALUE
        - 2.37 * ROA_VALUE
        - 1.83 * FUTL_VALUE
        + 0.285 * INTWO_VALUE
        - 0.521 * CHIN_VALUE
    )
    expected_p = 1.0 / (1.0 + np.exp(-expected_o))

    assert o == pytest.approx(expected_o)
    assert p == pytest.approx(expected_p)
    assert r == pytest.approx(expected_p)

    assert report["inputs"] == list(config.OHLSON_FEATURES)
    assert report["outputs"] == list(config.OHLSON_OUTPUT_COLS)
    assert report["n_rows"] == 1
    assert report["risk_score"] == "ohlson_risk = ohlson_prob"


def test_add_ohlson_scores_missing_input_propagates_to_outputs() -> None:
    df = pd.DataFrame(
        {
            "size": pd.Series([pd.NA], dtype="Float64"),
            "tl_ta": pd.Series([TL_TA_VALUE], dtype="Float64"),
            "wc_ta": pd.Series([WC_TA_VALUE], dtype="Float64"),
            "cl_ca": pd.Series([CL_CA_VALUE], dtype="Float64"),
            "oeneg": pd.Series([OENEG_VALUE], dtype="Float64"),
            "roa": pd.Series([ROA_VALUE], dtype="Float64"),
            "futl": pd.Series([FUTL_VALUE], dtype="Float64"),
            "intwo": pd.Series([INTWO_VALUE], dtype="Float64"),
            "chin": pd.Series([CHIN_VALUE], dtype="Float64"),
        }
    )

    out, _ = add_ohlson_scores(df)

    assert pd.isna(out.loc[0, "ohlson_oscore"])
    assert pd.isna(out.loc[0, "ohlson_prob"])
    assert pd.isna(out.loc[0, "ohlson_risk"])
