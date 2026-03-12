from __future__ import annotations

from pathlib import Path

import pytask

from bankruptcy_prediction.config import (
    BLD_FIGURES,
    BLD_META,
    BLD_METRICS,
    BLD_TABLES,
    BUILD_REPORT_PATH,
)
from bankruptcy_prediction.final import build_report_functions
from bankruptcy_prediction.final.build_report_functions import (
    build_report_markdown,
    read_csv_if_exists,
    read_json_if_exists,
)

CLEANING_REPORT: Path = BLD_META / "cleaning_report.json"
VALIDATION_REPORT: Path = BLD_META / "validation_report.json"
LABEL_REPORT: Path = BLD_META / "label_report.json"

TABLE_PERFORMANCE: Path = BLD_TABLES / "table_model_performance.csv"
TABLE_CRISIS: Path = BLD_TABLES / "table_crisis.csv"
METRICS_BY_YEAR: Path = BLD_METRICS / "metrics_by_year.csv"

FIGURES_DIR: Path = BLD_FIGURES

DEPENDS_ON: dict[str, Path] = {
    "cleaning": CLEANING_REPORT,
    "validation": VALIDATION_REPORT,
    "label": LABEL_REPORT,
    "table_performance": TABLE_PERFORMANCE,
    "table_crisis": TABLE_CRISIS,
    "metrics_by_year": METRICS_BY_YEAR,
    "code": Path(build_report_functions.__file__),
}


@pytask.task
def task_build_report(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: Path = BUILD_REPORT_PATH,
) -> None:
    """Write the build report Markdown file."""
    produces.parent.mkdir(parents=True, exist_ok=True)

    cleaning = read_json_if_exists(depends_on["cleaning"])
    validation = read_json_if_exists(depends_on["validation"])
    label = read_json_if_exists(depends_on["label"])

    perf = read_csv_if_exists(depends_on["table_performance"])
    crisis = read_csv_if_exists(depends_on["table_crisis"])
    by_year = read_csv_if_exists(depends_on["metrics_by_year"])

    content = build_report_markdown(
        cleaning=cleaning,
        validation=validation,
        label=label,
        overall_performance=perf,
        crisis_performance=crisis,
        yearly_metrics=by_year,
        figures_dir=FIGURES_DIR,
    )

    produces.write_text(content, encoding="utf-8")
