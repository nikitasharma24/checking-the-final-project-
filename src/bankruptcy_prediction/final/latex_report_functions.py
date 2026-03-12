from __future__ import annotations

from pathlib import Path


def _ensure_exists(path: Path, *, what: str) -> None:
    """Ensure a path exists."""
    if path.exists():
        return
    msg = f"Missing {what}: {path}"
    raise FileNotFoundError(msg)


def _cleanup_latex_artifacts(out_dir: Path, stem: str) -> None:
    """Remove temporary LaTeX build files."""
    extensions = [".aux", ".bbl", ".blg", ".log", ".out", ".fls", ".fdb_latexmk"]
    for ext in extensions:
        path = out_dir / f"{stem}{ext}"
        if path.exists():
            path.unlink()


def validate_latex_inputs(*, tex_path: Path) -> None:
    """Validate that the LaTeX source file exists.

    Args:
        tex_path: Path to the LaTeX source file.

    Returns:
        None.
    """
    _ensure_exists(tex_path, what="LaTeX source")


def build_pdflatex_cmd(*, pdflatex: Path, tex_path: Path, out_dir: Path) -> list[str]:
    """Build the pdflatex command for one compilation pass.

    Args:
        pdflatex: Path to the pdflatex executable.
        tex_path: Path to the LaTeX source file.
        out_dir: Directory where build outputs should be written.

    Returns:
        Command list suitable for subprocess.run.
    """
    return [
        str(pdflatex),
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={out_dir}",
        str(tex_path),
    ]
