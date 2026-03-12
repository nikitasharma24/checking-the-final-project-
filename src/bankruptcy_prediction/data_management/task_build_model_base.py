from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction import config
from bankruptcy_prediction.config import (
    BLD_DATA_VALIDATED,
    BLD_FEATURES,
    BLD_META,
    BLD_MODEL_BASE,
    BLD_TABLES,
)
from bankruptcy_prediction.data_management import label_functions, ratios_functions
from bankruptcy_prediction.data_management.label_functions import build_failure_label
from bankruptcy_prediction.data_management.ratios_functions import compute_ratios

VALIDATED_DATA: Path = BLD_DATA_VALIDATED / "validated_compustat.parquet"

MODEL_DIR: Path = BLD_FEATURES / "model"
TABLE_DIR: Path = BLD_TABLES
META_DIR: Path = BLD_META

MODEL_BASE: Path = BLD_MODEL_BASE
RATIO_LABEL_REPORT: Path = META_DIR / "ratio_label_report.json"
LABEL_REPORT: Path = META_DIR / "label_report.json"
FAILURE_BY_YEAR: Path = TABLE_DIR / "failure_counts_by_year.csv"

DEPENDS_ON: dict[str, Path] = {
    "data": VALIDATED_DATA,
    "code_task": Path(__file__),
    "code_config": Path(config.__file__),
    "code_label": Path(label_functions.__file__),
    "code_ratios": Path(ratios_functions.__file__),
}

PRODUCES: dict[str, Path] = {
    "model_base": MODEL_BASE,
    "label_report": LABEL_REPORT,
    "ratio_label_report": RATIO_LABEL_REPORT,
    "failure_by_year": FAILURE_BY_YEAR,
}


@pytask.task
def task_build_model_base(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Build the model base dataset with failure labels and ratios.

    This task reads the validated firm-year panel, constructs the forward-looking
    failure label Failure(i, t+1), computes derived accounting ratios and
    features, and writes a single modeling table used by all downstream model
    tasks.

    Artifacts written:
        - bld/02_features/model/model_base.parquet
        - bld/00_meta/label_report.json
        - bld/00_meta/ratio_label_report.json
        - bld/06_tables/failure_counts_by_year.csv

    Args:
        depends_on: Mapping of pinned input paths for data and source files.
        produces: Mapping of output artifact paths.

    Returns:
        None.
    """
    for path in produces.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(depends_on["data"])

    df_labeled, label_report = build_failure_label(df, window_days=365)
    df_model, ratio_report = compute_ratios(df_labeled)

    keep_cols = [
        "gvkey",
        "fyear",
        "datadate",
        "dlrsn",
        "dldte",
        "sic",
        "failure",
        "wc_ta",
        "re_ta",
        "ebit_ta",
        "sale_ta",
        "tl_ta",
        "ca_cl",
        "roa",
        "mve_tl",
        "mve",
        "size",
        "cl_ca",
        "oeneg",
        "futl",
        "intwo",
        "chin",
    ]

    if "cf_tl" in df_model.columns:
        keep_cols.append("cf_tl")

    existing_cols = [col for col in keep_cols if col in df_model.columns]
    df_out = df_model[existing_cols].copy()

    df_out.to_parquet(produces["model_base"], index=False)
    produces["label_report"].write_text(json.dumps(label_report, indent=2))

    combined_report = {
        "label": label_report,
        "ratios": ratio_report,
        "n_rows_model_base": len(df_out),
        "n_cols_model_base": int(df_out.shape[1]),
        "model_base_path": str(produces["model_base"]),
    }
    produces["ratio_label_report"].write_text(json.dumps(combined_report, indent=2))

    failures_by_year = (
        df_out.groupby("fyear", as_index=False)["failure"]
        .agg(n_failures="sum", failure_rate="mean", n_rows="count")
        .sort_values("fyear")
    )
    failures_by_year.to_csv(produces["failure_by_year"], index=False)
