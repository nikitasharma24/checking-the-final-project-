from __future__ import annotations

import json
from pathlib import Path

from pytask import task

from bankruptcy_prediction.config import BLD_REPORT, BLD_TABLES
from bankruptcy_prediction.final import report_tables

OUT_DIR: Path = BLD_REPORT / "latex_tables"
MANIFEST: Path = OUT_DIR / "latex_tables_manifest.json"

OUT_MODEL_PERF: Path = OUT_DIR / "table_model_performance.tex"
OUT_CRISIS: Path = OUT_DIR / "table_crisis.tex"
OUT_FAILURE_COUNTS: Path = OUT_DIR / "failure_counts_by_year.tex"

DEPENDS_ON: dict[str, Path] = {
    "model_performance": BLD_TABLES / "table_model_performance.csv",
    "crisis": BLD_TABLES / "table_crisis.csv",
    "failure_counts": BLD_TABLES / "failure_counts_by_year.csv",
    "code": Path(report_tables.__file__),
}

PRODUCES: dict[str, Path] = {
    "model_performance": OUT_MODEL_PERF,
    "crisis": OUT_CRISIS,
    "failure_counts": OUT_FAILURE_COUNTS,
    "manifest": MANIFEST,
}


@task(id="report_tables")
def task_report_tables(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: dict[str, Path] = PRODUCES,
) -> None:
    """Export LaTeX-ready tables for the final report."""
    _ = depends_on

    produces["manifest"].parent.mkdir(parents=True, exist_ok=True)
    manifest = report_tables.export_all_report_tables(bld=BLD_TABLES.parent)
    produces["manifest"].write_text(json.dumps(manifest, indent=2), encoding="utf-8")
