from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytask

from bankruptcy_prediction.config import BLD_DATA_CLEAN, BLD_DATA_VALIDATED, BLD_META
from bankruptcy_prediction.data_management.validation_functions import (
    validate_compustat,
)

CLEAN_DATA: Path = BLD_DATA_CLEAN / "clean_compustat.parquet"
VALIDATED_DATA: Path = BLD_DATA_VALIDATED / "validated_compustat.parquet"
VALIDATION_REPORT: Path = BLD_META / "validation_report.json"


@pytask.task
def task_validate_compustat(
    depends_on: Path = CLEAN_DATA,
    produces: Path = VALIDATED_DATA,
) -> None:
    """Validate cleaned Compustat data and write validated outputs."""
    produces.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_REPORT.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(depends_on)
    df_validated, report = validate_compustat(df)

    df_validated.to_parquet(produces, index=False)
    VALIDATION_REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
