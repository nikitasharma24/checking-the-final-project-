from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import BLD_DATA_CLEAN, BLD_DATA_RAW, BLD_META
from bankruptcy_prediction.data_management.cleaning_functions import clean_compustat

RAW_EXTRACTED: Path = BLD_DATA_RAW / "compustat_annual_main_2000_2024.csv"
CLEAN_PARQUET: Path = BLD_DATA_CLEAN / "clean_compustat.parquet"
CLEAN_REPORT: Path = BLD_META / "cleaning_report.json"


@pytask.task
def task_clean_compustat(
    depends_on: Path = RAW_EXTRACTED,
    produces: Path = CLEAN_PARQUET,
) -> None:
    """Clean the extracted Compustat CSV and write cleaned outputs."""
    if not depends_on.exists():
        msg = f"Extracted CSV not found: {depends_on}"
        raise FileNotFoundError(msg)

    produces.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_REPORT.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(depends_on)
    df_clean, report = clean_compustat(df_raw)

    df_clean.to_parquet(produces, index=False)
    CLEAN_REPORT.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
