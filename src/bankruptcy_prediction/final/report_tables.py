from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class LatexTableSpec:
    """Specification for exporting one CSV table to a LaTeX file."""

    name: str
    csv_path: Path
    tex_path: Path
    caption: str
    label: str


def read_csv_table(path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame."""
    return pd.read_csv(path)


def _format_float(x: float, fmt: str) -> str:
    """Format a float for LaTeX output."""
    try:
        return fmt.format(float(x))
    except (TypeError, ValueError):
        return str(x)


def _pretty_model_name(name: str) -> str:
    """Convert internal model names to presentation names."""
    mapping = {
        "altman": "Altman",
        "ohlson": "Ohlson",
        "zmijewski": "Zmijewski",
        "logit": "Logit",
        "probit": "Probit",
        "neural_network": "Neural network",
    }
    return mapping.get(str(name), str(name))


def _pretty_period_name(name: str) -> str:
    """Convert internal period names to presentation names."""
    mapping = {
        "gfc_2008_2009": "GFC (2008--2009)",
        "covid_2020_2021": "COVID (2020--2021)",
        "non_crisis": "Non-crisis",
    }
    return mapping.get(str(name), str(name))


def _select_report_columns(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Select and rename columns for report tables."""
    if table_name == "model_performance":
        cols = [
            "model",
            "n_used",
            "roc_auc",
            "pr_auc",
            "recall_top_1pct",
            "recall_top_5pct",
        ]
        out = df.loc[:, cols].copy()
        out["model"] = out["model"].map(_pretty_model_name)
        out = out.sort_values("roc_auc", ascending=False)
        return out.rename(
            columns={
                "model": "Model",
                "n_used": "N",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "recall_top_1pct": "Recall@Top1\\%",
                "recall_top_5pct": "Recall@Top5\\%",
            }
        )

    if table_name == "failure_counts_by_year":
        cols = ["fyear", "n_failures", "failure_rate", "n_rows"]
        out = df.loc[:, cols].copy()
        out = out.sort_values("fyear")
        return out.rename(
            columns={
                "fyear": "Fiscal year",
                "n_failures": "Failures",
                "failure_rate": "Failure rate",
                "n_rows": "Observations",
            }
        )

    if table_name == "crisis_performance":
        cols = [
            "model",
            "period",
            "n_used",
            "roc_auc",
            "pr_auc",
            "recall_top_1pct",
            "recall_top_5pct",
        ]
        out = df.loc[:, cols].copy()
        out["model"] = out["model"].map(_pretty_model_name)
        out["period"] = out["period"].map(_pretty_period_name)

        period_order = {
            "GFC (2008--2009)": 0,
            "COVID (2020--2021)": 1,
            "Non-crisis": 2,
        }
        out["_period_order"] = out["period"].map(period_order).fillna(99)
        out = out.sort_values(["_period_order", "roc_auc"], ascending=[True, False])
        out = out.drop(columns="_period_order")

        return out.rename(
            columns={
                "model": "Model",
                "period": "Period",
                "n_used": "N",
                "roc_auc": "ROC-AUC",
                "pr_auc": "PR-AUC",
                "recall_top_1pct": "Recall@Top1\\%",
                "recall_top_5pct": "Recall@Top5\\%",
            }
        )

    return df.copy()


def _tabular_from_dataframe(
    df: pd.DataFrame,
    *,
    index: bool,
    float_format: str,
) -> str:
    """Render the DataFrame as a LaTeX tabular string."""
    out = df.copy()

    if "N" in out.columns:
        out["N"] = pd.to_numeric(out["N"], errors="coerce").astype("Int64")

    if "Observations" in out.columns:
        out["Observations"] = pd.to_numeric(
            out["Observations"], errors="coerce"
        ).astype("Int64")

    return out.to_latex(
        index=index,
        escape=True,
        caption=None,
        label=None,
        longtable=False,
        na_rep="",
        float_format=lambda x: _format_float(x, float_format),
        bold_rows=False,
        multicolumn=True,
        multicolumn_format="c",
        column_format=None,
    )


def dataframe_to_latex(
    df: pd.DataFrame,
    *,
    caption: str,
    label: str,
    index: bool = False,
    float_format: str = "{:.4f}",
) -> str:
    """Convert a DataFrame to a LaTeX table environment string."""
    tabular = _tabular_from_dataframe(df, index=index, float_format=float_format)
    return (
        "\\begin{table}[H]\n"
        "\\centering\n"
        "\\small\n"
        "\\adjustbox{max width=\\textwidth}{%\n"
        f"{tabular}\n"
        "}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{table}\n"
    )


def export_latex_table(spec: LatexTableSpec) -> Path:
    """Export one CSV table to a LaTeX file."""
    df = read_csv_table(spec.csv_path)
    df = _select_report_columns(df, spec.name)
    latex = dataframe_to_latex(
        df,
        caption=spec.caption,
        label=spec.label,
        index=False,
    )

    spec.tex_path.parent.mkdir(parents=True, exist_ok=True)
    spec.tex_path.write_text(latex, encoding="utf-8")
    return spec.tex_path


def build_report_table_specs(bld: Path) -> list[LatexTableSpec]:
    """Create the list of LaTeX table exports for the report."""
    tables_dir = bld / "06_tables"
    out_dir = bld / "08_report" / "latex_tables"

    return [
        LatexTableSpec(
            name="model_performance",
            csv_path=tables_dir / "table_model_performance.csv",
            tex_path=out_dir / "table_model_performance.tex",
            caption="Overall model performance (ROC-AUC, PR-AUC, recall@top-k).",
            label="tab:model_performance",
        ),
        LatexTableSpec(
            name="crisis_performance",
            csv_path=tables_dir / "table_crisis.csv",
            tex_path=out_dir / "table_crisis.tex",
            caption="Model performance by crisis window and non-crisis baseline.",
            label="tab:crisis_performance",
        ),
        LatexTableSpec(
            name="failure_counts_by_year",
            csv_path=tables_dir / "failure_counts_by_year.csv",
            tex_path=out_dir / "failure_counts_by_year.tex",
            caption="Failure counts and base rates by fiscal year.",
            label="tab:failure_counts_by_year",
        ),
    ]


def export_all_report_tables(bld: Path) -> dict[str, str]:
    """Export all report tables and return a manifest.

    Args:
        bld: Build directory root.

    Returns:
        Mapping from table name to output .tex path as string.
    """
    specs = build_report_table_specs(bld)
    manifest: dict[str, str] = {}
    for spec in specs:
        out_path = export_latex_table(spec)
        manifest[spec.name] = str(out_path)
    return manifest


def _spec_by_name(bld: Path, name: str) -> LatexTableSpec:
    """Return the table spec with a given name."""
    for spec in build_report_table_specs(bld):
        if spec.name == name:
            return spec
    msg = f"Unknown table spec name: {name}"
    raise ValueError(msg)


def export_model_performance_table(*, bld: Path) -> Path:
    """Export the overall model performance table."""
    return export_latex_table(_spec_by_name(bld, "model_performance"))


def export_table_crisis(*, bld: Path) -> Path:
    """Export the crisis performance table."""
    return export_latex_table(_spec_by_name(bld, "crisis_performance"))


def export_failure_counts_table(*, bld: Path) -> Path:
    """Export failure counts by year table."""
    return export_latex_table(_spec_by_name(bld, "failure_counts_by_year"))
