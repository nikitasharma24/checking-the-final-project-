from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from pytask import task

from bankruptcy_prediction.config import BLD_FIGURES, BLD_REPORT
from bankruptcy_prediction.final.latex_report_functions import (
    _cleanup_latex_artifacts,
    build_pdflatex_cmd,
    validate_latex_inputs,
)

OUT_DIR: Path = BLD_REPORT
LATEX_TABLES_DIR: Path = OUT_DIR / "latex_tables"
FIGURES_DIR: Path = BLD_FIGURES


def _repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[3]


def _report_tex_path() -> Path:
    """Return the path to documents/report.tex."""
    return _repo_root() / "documents" / "report.tex"


def _refs_bib_path() -> Path:
    """Return the path to documents/refs.bib."""
    return _repo_root() / "documents" / "refs.bib"


def _pdflatex_path() -> Path:
    """Return the resolved pdflatex executable path."""
    found = shutil.which("pdflatex")
    if found is None:
        msg = "pdflatex executable not found on PATH."
        raise FileNotFoundError(msg)
    return Path(found)


def _bibtex_path() -> Path:
    """Return the resolved bibtex executable path."""
    found = shutil.which("bibtex")
    if found is None:
        msg = "bibtex executable not found on PATH."
        raise FileNotFoundError(msg)
    return Path(found)


def _run_pdflatex(*, pdflatex: Path, tex: Path, out_dir: Path) -> None:
    """Run pdflatex once."""
    cmd = build_pdflatex_cmd(pdflatex=pdflatex, tex_path=tex, out_dir=out_dir)
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        cwd=_repo_root(),
    )
    if proc.returncode == 0:
        return
    out = proc.stderr.strip() or proc.stdout.strip()
    msg = f"pdflatex failed. Output:\n{out}"
    raise RuntimeError(msg)


def _run_bibtex(*, bibtex: Path, aux_stem: str) -> None:
    """Run bibtex once for the report."""
    env = dict(os.environ)
    bibinputs = str((_repo_root() / "documents").resolve())
    existing = env.get("BIBINPUTS", "")
    sep = os.pathsep
    env["BIBINPUTS"] = (
        f"{bibinputs}{sep}{existing}" if existing else f"{bibinputs}{sep}"
    )

    cmd = [str(bibtex), aux_stem]
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        cwd=OUT_DIR,
        env=env,
    )
    if proc.returncode == 0:
        return
    out = proc.stderr.strip() or proc.stdout.strip()
    msg = f"bibtex failed. Output:\n{out}"
    raise RuntimeError(msg)


DEPENDS_ON: dict[str, Path] = {
    "report_tex": _report_tex_path(),
    "refs_bib": _refs_bib_path(),
    "table_model_performance": LATEX_TABLES_DIR / "table_model_performance.tex",
    "table_crisis": LATEX_TABLES_DIR / "table_crisis.tex",
    "failure_counts_by_year": LATEX_TABLES_DIR / "failure_counts_by_year.tex",
    "fig_overall_roc": FIGURES_DIR / "overall_roc_auc_by_model.png",
    "fig_overall_pr": FIGURES_DIR / "overall_pr_auc_by_model.png",
    "fig_overall_recall": FIGURES_DIR / "overall_recall_top5_by_model.png",
    "fig_roc_period": FIGURES_DIR / "roc_auc_by_period.png",
    "fig_recall_period": FIGURES_DIR / "recall_top5_by_period.png",
    "fig_roc_year_classical": FIGURES_DIR / "roc_auc_by_year_classical.png",
    "fig_roc_year_trained": FIGURES_DIR / "roc_auc_by_year_trained.png",
    "fig_pr_year_classical": FIGURES_DIR / "pr_auc_by_year_classical.png",
    "fig_pr_year_trained": FIGURES_DIR / "pr_auc_by_year_trained.png",
}

PRODUCES: Path = OUT_DIR / "report.pdf"


@task(id="build_latex_report")
def task_build_latex_report(
    depends_on: dict[str, Path] = DEPENDS_ON,
    produces: Path = PRODUCES,
) -> None:
    """Compile the LaTeX report into PDF."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tex = depends_on["report_tex"]
    bib = depends_on["refs_bib"]

    validate_latex_inputs(tex_path=tex)
    if not bib.exists():
        msg = f"Missing bibliography file: {bib}"
        raise FileNotFoundError(msg)

    pdflatex = _pdflatex_path()
    bibtex = _bibtex_path()

    _run_pdflatex(pdflatex=pdflatex, tex=tex, out_dir=OUT_DIR)
    _run_bibtex(bibtex=bibtex, aux_stem=tex.stem)
    _run_pdflatex(pdflatex=pdflatex, tex=tex, out_dir=OUT_DIR)
    _run_pdflatex(pdflatex=pdflatex, tex=tex, out_dir=OUT_DIR)

    built = OUT_DIR / f"{tex.stem}.pdf"
    if not built.exists():
        msg = f"Expected PDF not produced: {built}"
        raise RuntimeError(msg)

    if built != produces:
        produces.write_bytes(built.read_bytes())

    _cleanup_latex_artifacts(OUT_DIR, tex.stem)
