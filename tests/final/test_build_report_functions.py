from __future__ import annotations

from pathlib import Path

import pandas as pd

from bankruptcy_prediction.final.build_report_functions import (
    build_report_markdown,
    read_csv_if_exists,
    read_json_if_exists,
)

EXPECTED_TWO_ROWS = 2


def test_read_json_if_exists_missing(tmp_path: Path) -> None:
    path = tmp_path / "missing.json"
    out = read_json_if_exists(path)
    assert out == {}


def test_read_json_if_exists_present(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text('{"a": 1, "b": "c"}', encoding="utf-8")
    out = read_json_if_exists(path)
    assert out["a"] == 1
    assert out["b"] == "c"


def test_read_csv_if_exists_missing(tmp_path: Path) -> None:
    path = tmp_path / "missing.csv"
    out = read_csv_if_exists(path)
    assert isinstance(out, pd.DataFrame)
    assert out.empty


def test_read_csv_if_exists_present(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("col1,col2\n1,a\n2,b\n", encoding="utf-8")
    out = read_csv_if_exists(path)

    assert list(out.columns) == ["col1", "col2"]
    assert len(out) == EXPECTED_TWO_ROWS


def test_build_report_markdown_minimal_sections(tmp_path: Path) -> None:
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    md = build_report_markdown(
        cleaning={},
        validation={},
        label={},
        overall_performance=pd.DataFrame(),
        crisis_performance=pd.DataFrame(),
        yearly_metrics=pd.DataFrame(),
        figures_dir=figures_dir,
    )

    assert isinstance(md, str)
    assert "# Build Report" in md
    assert "## Reproduce This Build" in md
    assert "## Outputs Index" in md
    assert "## Failure Definition (Locked)" in md
    assert "## Model Specifications (Locked)" in md
    assert "## Model Performance (Overall)" in md
    assert "## Crisis Performance (by window)" in md
    assert "## Time-Series Performance" in md
    assert "## Figures" in md


def test_build_report_contains_correct_altman_equation(tmp_path: Path) -> None:
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    md = build_report_markdown(
        cleaning={},
        validation={},
        label={},
        overall_performance=pd.DataFrame(),
        crisis_performance=pd.DataFrame(),
        yearly_metrics=pd.DataFrame(),
        figures_dir=figures_dir,
    )

    assert (
        "Z = 1.2(WC/TA) + 1.4(RE/TA) + 3.3(EBIT/TA) + 0.6(MVE/TL) + 1.0(Sales/TA)" in md
    )


def test_build_report_markdown_with_content(tmp_path: Path) -> None:
    cleaning = {"n_rows": 10}
    validation = {"n_duplicates": 0}
    label = {"failure_definition": "forward-looking"}

    overall = pd.DataFrame(
        {
            "model": ["altman", "ohlson"],
            "roc_auc": [0.6, 0.7],
            "pr_auc": [0.01, 0.02],
            "recall_top_1pct": [0.0, 0.1],
            "recall_top_5pct": [0.5, 0.6],
        }
    )

    crisis = pd.DataFrame(
        {
            "model": ["altman", "ohlson"],
            "period": ["non_crisis", "non_crisis"],
            "start_year": [pd.NA, pd.NA],
            "end_year": [pd.NA, pd.NA],
            "roc_auc": [0.6, 0.8],
            "pr_auc": [0.01, 0.03],
            "recall_top_5pct": [0.5, 0.7],
        }
    )

    yearly = pd.DataFrame(
        {
            "model": ["altman", "altman"],
            "year": [2000, 2001],
            "roc_auc": [pd.NA, 0.55],
            "pr_auc": [pd.NA, 0.02],
            "n_failures": [0, 1],
        }
    )

    figures_dir = tmp_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    (figures_dir / "x.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    md = build_report_markdown(
        cleaning=cleaning,
        validation=validation,
        label=label,
        overall_performance=overall,
        crisis_performance=crisis,
        yearly_metrics=yearly,
        figures_dir=figures_dir,
    )

    assert "## Model Performance (Overall)" in md
    assert "### Ranking by ROC-AUC" in md
    assert "## Crisis Performance (by window)" in md
    assert "### non_crisis" in md
    assert "Top models (by ROC-AUC):" in md
    assert "## Time-Series Performance" in md
    assert "Years with **0 failures**" in md
    assert "## Figures" in md
    assert "bld/07_figures/x.png" in md
    assert "## Cleaning Summary" in md
    assert "## Validation Summary" in md
    assert "## Label Summary" in md


def test_build_report_handles_missing_columns_gracefully(tmp_path: Path) -> None:
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    overall_bad = pd.DataFrame({"model": ["altman"], "roc_auc": [0.6]})
    crisis_bad = pd.DataFrame({"model": ["altman"], "period": ["non_crisis"]})
    yearly_bad = pd.DataFrame({"model": ["altman"], "year": [2000]})

    md = build_report_markdown(
        cleaning={},
        validation={},
        label={},
        overall_performance=overall_bad,
        crisis_performance=crisis_bad,
        yearly_metrics=yearly_bad,
        figures_dir=figures_dir,
    )

    assert "Missing required columns" in md
