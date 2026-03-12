from __future__ import annotations

from pathlib import Path

import pandas as pd

from bankruptcy_prediction.final.report_tables import (
    LatexTableSpec,
    dataframe_to_latex,
    export_latex_table,
)


def test_dataframe_to_latex_contains_caption_and_label() -> None:
    df = pd.DataFrame({"model": ["a"], "roc_auc": [0.7]})

    latex = dataframe_to_latex(df, caption="My caption", label="tab:my_label")

    assert "My caption" in latex
    assert "tab:my_label" in latex
    assert "\\begin{table}" in latex or "\\begin{tabular}" in latex


def test_export_latex_table_writes_file(tmp_path: Path) -> None:
    csv_path = tmp_path / "in.csv"
    tex_path = tmp_path / "out.tex"

    pd.DataFrame({"x": [1], "y": [2]}).to_csv(csv_path, index=False)

    spec = LatexTableSpec(
        name="toy",
        csv_path=csv_path,
        tex_path=tex_path,
        caption="Toy table",
        label="tab:toy",
    )

    out = export_latex_table(spec)

    assert out.exists()
    txt = out.read_text(encoding="utf-8")
    assert "Toy table" in txt
    assert "tab:toy" in txt
