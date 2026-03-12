from __future__ import annotations

from pathlib import Path

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

SRC: Path = Path(__file__).parent.resolve()
ROOT: Path = SRC.joinpath("..", "..").resolve()

BLD: Path = ROOT.joinpath("bld").resolve()

RAW_DATA_DIR: Path = SRC.joinpath("data", "raw").resolve()

DOCUMENTS: Path = ROOT.joinpath("documents").resolve()

# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------

SEED: int = 12345

# -----------------------------------------------------------------------------
# Time splits (locked evaluation design)
# -----------------------------------------------------------------------------

TRAIN_START_YEAR: int = 2000
TRAIN_END_YEAR: int = 2016
TEST_START_YEAR: int = 2017
TEST_END_YEAR: int = 2025

# -----------------------------------------------------------------------------
# Crisis windows (locked)
# -----------------------------------------------------------------------------

BASELINE_YEARS: tuple[int, int] = (2000, 2025)

CRISIS_WINDOWS: dict[str, tuple[int, int]] = {
    "gfc_2008_2009": (2008, 2009),
    "covid_2020_2021": (2020, 2021),
}

# -----------------------------------------------------------------------------
# Columns (single source of truth)
# -----------------------------------------------------------------------------

ID_COLS: tuple[str, ...] = ("gvkey", "fyear")
YEAR_COL: str = "fyear"
TARGET_COL: str = "failure"

# -----------------------------------------------------------------------------
# Feature sets
# -----------------------------------------------------------------------------

ALTMAN_FEATURES: tuple[str, ...] = (
    "wc_ta",
    "re_ta",
    "ebit_ta",
    "mve_tl",
    "sale_ta",
)

ALTMAN_OUTPUT_COLS: tuple[str, ...] = (
    "altman_z",
    "altman_risk",
)

OHLSON_FEATURES: tuple[str, ...] = (
    "size",
    "tl_ta",
    "wc_ta",
    "cl_ca",
    "oeneg",
    "roa",
    "futl",
    "intwo",
    "chin",
)

OHLSON_OUTPUT_COLS: tuple[str, ...] = (
    "ohlson_oscore",
    "ohlson_prob",
    "ohlson_risk",
)

ZMIJEWSKI_FEATURES: tuple[str, ...] = (
    "roa",
    "tl_ta",
    "ca_cl",
)

ZMIJEWSKI_OUTPUT_COLS: tuple[str, ...] = (
    "zmijewski_z",
    "zmijewski_prob",
    "zmijewski_risk",
)

NEURAL_NETWORK_FEATURES: tuple[str, ...] = ALTMAN_FEATURES

NEURAL_NETWORK_OUTPUT_COLS: tuple[str, ...] = (
    "neural_network_probability",
    "neural_network_risk_score",
)

LOGIT_FEATURES: tuple[str, ...] = ALTMAN_FEATURES

LOGIT_OUTPUT_COLS: tuple[str, ...] = (
    "logit_prob",
    "logit_risk",
)

PROBIT_FEATURES: tuple[str, ...] = ALTMAN_FEATURES

PROBIT_OUTPUT_COLS: tuple[str, ...] = (
    "probit_prob",
    "probit_risk",
)

# -----------------------------------------------------------------------------
# Standard thresholds used in evaluation (avoid magic numbers)
# -----------------------------------------------------------------------------

DEFAULT_THRESHOLD: float = 0.50
TOP_K_PCTS: tuple[float, ...] = (0.01, 0.05)
EVAL_TOP_SHARES: tuple[float, ...] = (0.01, 0.05)

# -----------------------------------------------------------------------------
# Schema requirements (pipeline contracts)
# -----------------------------------------------------------------------------

REQUIRED_BASE_COLUMNS: tuple[str, ...] = (
    "gvkey",
    "fyear",
    "datadate",
    "sic",
    "indfmt",
    "datafmt",
    "consol",
    "curcd",
    "costat",
    "at",
)

REQUIRED_FOR_LABEL: tuple[str, ...] = (
    "dlrsn",
    "dldte",
)

REQUIRED_FOR_ALTMAN: tuple[str, ...] = (
    "act",
    "lct",
    "at",
    "re",
    "ebit",
    "sale",
    "lt",
    "mkvalt",
    "prcc_f",
    "csho",
)

REQUIRED_FOR_ZMIJEWSKI: tuple[str, ...] = (
    "ni",
    "at",
    "lt",
    "act",
    "lct",
)

REQUIRED_FOR_OHLSON_CORE: tuple[str, ...] = (
    "at",
    "lt",
    "act",
    "lct",
    "ni",
    "oancf",
)

VALIDATION_DIAGNOSTIC_COLS: tuple[str, ...] = (
    "at",
    "lt",
    "lct",
    "act",
    "re",
    "ebit",
    "sale",
    "ni",
    "oancf",
    "mkvalt",
    "prcc_f",
    "csho",
    "xint",
)

# -----------------------------------------------------------------------------
# Canonical bld/ layout (do NOT version control)
# -----------------------------------------------------------------------------

BLD_META: Path = BLD.joinpath("00_meta")
BLD_DATA: Path = BLD.joinpath("01_data")
BLD_FEATURES: Path = BLD.joinpath("02_features")
BLD_MODELS: Path = BLD.joinpath("03_models")
BLD_PREDICTIONS: Path = BLD.joinpath("04_predictions")
BLD_METRICS: Path = BLD.joinpath("05_metrics")
BLD_TABLES: Path = BLD.joinpath("06_tables")
BLD_FIGURES: Path = BLD.joinpath("07_figures")
BLD_REPORT: Path = BLD.joinpath("08_report")

BLD_DATA_RAW: Path = BLD_DATA.joinpath("raw")
BLD_DATA_VALIDATED: Path = BLD_DATA.joinpath("validated")
BLD_DATA_CLEAN: Path = BLD_DATA.joinpath("clean")

BLD_DATA_MODEL: Path = BLD_FEATURES.joinpath("model")
BLD_MODEL_BASE: Path = BLD_FEATURES.joinpath("model", "model_base.parquet")

# -----------------------------------------------------------------------------
# Prediction artifacts: centralized mapping for evaluation tasks
# -----------------------------------------------------------------------------

PRED_PATHS_BY_MODEL: dict[str, Path] = {
    "altman": BLD_PREDICTIONS.joinpath("pred_altman.parquet"),
    "ohlson": BLD_PREDICTIONS.joinpath("pred_ohlson.parquet"),
    "zmijewski": BLD_PREDICTIONS.joinpath("pred_zmijewski.parquet"),
    "logit": BLD_PREDICTIONS.joinpath("pred_logit.parquet"),
    "probit": BLD_PREDICTIONS.joinpath("pred_probit.parquet"),
    "neural_network": BLD_PREDICTIONS.joinpath("pred_neural_network.parquet"),
}

PREDICTION_SCORE_COLS: dict[str, str] = {
    "altman": "altman_risk",
    "ohlson": "ohlson_prob",
    "zmijewski": "zmijewski_risk",
    "logit": "logit_risk",
    "probit": "probit_risk",
    "neural_network": "neural_network_risk_score",
}

BUILD_REPORT_DEPENDS_ON: tuple[Path, ...] = (
    BLD_META / "cleaning_report.json",
    BLD_META / "validation_report.json",
    BLD_META / "label_report.json",
    BLD_TABLES / "table_model_performance.csv",
    BLD_TABLES / "table_crisis.csv",
    BLD_METRICS / "metrics_by_year.csv",
)

BUILD_REPORT_PATH: Path = BLD_REPORT / "build_report.md"
