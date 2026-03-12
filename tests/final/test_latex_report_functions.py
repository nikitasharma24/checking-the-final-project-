from __future__ import annotations

from pathlib import Path

import pytest

from bankruptcy_prediction.final.latex_report_functions import (
    build_pdflatex_cmd,
    validate_latex_inputs,
)


def test_validate_latex_inputs_missing_source(tmp_path: Path) -> None:
    tex = tmp_path / "missing.tex"

    with pytest.raises(FileNotFoundError, match="Missing LaTeX source"):
        validate_latex_inputs(tex_path=tex)


def test_build_pdflatex_cmd_returns_expected_command(tmp_path: Path) -> None:
    pdflatex = Path("/usr/bin/pdflatex")
    tex = tmp_path / "report.tex"
    out_dir = tmp_path / "out"

    cmd = build_pdflatex_cmd(
        pdflatex=pdflatex,
        tex_path=tex,
        out_dir=out_dir,
    )

    assert cmd == [
        str(pdflatex),
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={out_dir}",
        str(tex),
    ]
