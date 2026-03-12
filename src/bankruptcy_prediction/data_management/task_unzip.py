from __future__ import annotations

import zipfile
from pathlib import Path

import pytask

from bankruptcy_prediction.config import BLD_DATA_RAW, RAW_DATA_DIR

RAW_ZIP: Path = RAW_DATA_DIR / "compustat_annual_main_2000_2024.zip"
EXTRACTED_CSV: Path = BLD_DATA_RAW / "compustat_annual_main_2000_2024.csv"


def extract_single_csv(zip_path: Path, output_path: Path) -> None:
    """Extract the first non-metadata CSV from a zip archive."""
    if not zip_path.exists():
        msg = f"Missing zip archive: {zip_path}"
        raise FileNotFoundError(msg)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [
            name
            for name in zf.namelist()
            if name.lower().endswith(".csv")
            and not name.startswith("__MACOSX")
            and not name.endswith("/")
        ]

        if not csv_names:
            msg = f"No CSV found in archive: {zip_path}"
            raise FileNotFoundError(msg)

        with zf.open(csv_names[0]) as src, output_path.open("wb") as dst:
            dst.write(src.read())


@pytask.task
def task_unzip_compustat(
    depends_on: Path = RAW_ZIP,
    produces: Path = EXTRACTED_CSV,
) -> None:
    """Extract the raw Compustat CSV into the build directory."""
    extract_single_csv(depends_on, produces)
