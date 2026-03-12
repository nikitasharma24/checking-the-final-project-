from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_json_if_exists(path: Path) -> dict[str, Any]:
    """Read a JSON file if it exists, else return an empty dict.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON content if the file exists, otherwise an empty dict.
    """
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    """Read a CSV file if it exists, else return an empty DataFrame.

    Args:
        path: Path to the CSV file.

    Returns:
        DataFrame if the file exists, otherwise an empty DataFrame.
    """
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _format_kv_block(title: str, data: dict[str, Any]) -> str:
    """Format a dictionary as a markdown key-value section.

    Args:
        title: Section title.
        data: Key-value mapping.

    Returns:
        Markdown section string.
    """
    if not data:
        return f"## {title}\n\n_Not available yet._\n"

    lines: list[str] = [f"## {title}", ""]
    for key, value in data.items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    return "\n".join(lines)


def _format_repro_section() -> str:
    """Return the reproducibility section.

    Returns:
        Markdown section with rebuild commands.
    """
    return (
        "## Reproduce This Build\n\n"
        "From a fresh clone, run:\n\n"
        "    rm -rf bld .pytask\n"
        "    pixi run pytest\n"
        "    pixi run pytask\n"
        "    pre-commit run --all-files\n\n"
    )


def _format_outputs_index() -> str:
    """Return a compact outputs index for graders.

    Returns:
        Markdown section listing key outputs and paths.
    """
    lines: list[str] = [
        "## Outputs Index",
        "",
        "- `bld/08_report/build_report.md`",
        "- `bld/08_report/paper.md`",
        "- `bld/06_tables/table_model_performance.csv`",
        "- `bld/06_tables/table_crisis.csv`",
        "- `bld/05_metrics/metrics_by_year.csv`",
        "- `bld/07_figures/overall_roc_auc_by_model.png`",
        "- `bld/07_figures/roc_auc_by_year_classical.png`",
        "- `bld/07_figures/roc_auc_by_year_trained.png`",
        "",
    ]
    return "\n".join(lines)


def _format_model_specifications() -> str:
    """Return the locked model specification section.

    Returns:
        Markdown section describing the implemented models.
    """
    lines: list[str] = [
        "## Model Specifications (Locked)",
        "",
        "This project compares three classical accounting-based bankruptcy models "
        "and three trained benchmark models. Model identities and core formulas "
        "are locked to the project specification.",
        "",
        "### Altman Z-score (Altman, 1968)",
        "",
        "Equation:",
        "",
        "- Z = 1.2(WC/TA) + 1.4(RE/TA) + 3.3(EBIT/TA) + 0.6(MVE/TL) + 1.0(Sales/TA)",
        "",
        "Evaluation uses `altman_risk = -Z` so that higher values imply higher "
        "failure risk.",
        "",
        "### Ohlson O-score (Ohlson, 1980)",
        "",
        "Core predictor set: SIZE, TLTA, WCTA, CLCA, OENEG, NITA, FUTL, INTWO, CHIN.",
        "",
        "### Zmijewski score (Zmijewski, 1984)",
        "",
        "Equation:",
        "",
        "- X = -4.336 - 4.513(NI/TA) + 5.679(TL/TA) + 0.004(CA/CL)",
        "",
        "Higher values imply higher failure probability.",
        "",
        "### Logit benchmark",
        "",
        "A trained logistic regression benchmark is estimated on the same five "
        "Altman ratios using the locked time split.",
        "",
        "### Probit benchmark",
        "",
        "A trained probit benchmark is estimated on the same five Altman ratios "
        "using the locked time split.",
        "",
        "### Neural network benchmark",
        "",
        "A feed-forward neural network is trained on the same five Altman ratios "
        "with deterministic settings and evaluated out-of-sample.",
        "",
    ]
    return "\n".join(lines)


def _format_overall_performance(df: pd.DataFrame) -> str:
    """Format overall model performance into markdown.

    Args:
        df: Overall performance table.

    Returns:
        Markdown section.
    """
    if df.empty:
        return "## Model Performance (Overall)\n\n_Not available yet._\n"

    needed = {"model", "roc_auc", "pr_auc", "recall_top_1pct", "recall_top_5pct"}
    missing = needed.difference(df.columns)
    if missing:
        miss = ", ".join(sorted(missing))
        return (
            f"## Model Performance (Overall)\n\n_Missing required columns: [{miss}]_\n"
        )

    df2 = df.copy()
    for col in ("roc_auc", "pr_auc", "recall_top_1pct", "recall_top_5pct"):
        df2[col] = pd.to_numeric(df2[col], errors="coerce")

    df2 = df2.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=False)
    if df2.empty:
        return "## Model Performance (Overall)\n\n_Not available yet._\n"

    best = df2.iloc[0]

    lines: list[str] = [
        "## Model Performance (Overall)",
        "",
        "This section summarizes unified evaluation across all implemented models.",
        "",
        (
            f"- Best model by ROC-AUC: **{best['model']}** "
            f"(ROC-AUC={best['roc_auc']:.3f}, PR-AUC={best['pr_auc']:.5f}, "
            f"Recall@Top5%={best['recall_top_5pct']:.3f})"
        ),
        "",
        "### Ranking by ROC-AUC",
        "",
    ]

    for i, row in enumerate(df2.itertuples(index=False), start=1):
        lines.append(
            f"{i}. **{row.model}** - ROC-AUC={row.roc_auc:.3f}, "
            f"PR-AUC={row.pr_auc:.5f}, Recall@Top1%={row.recall_top_1pct:.3f}, "
            f"Recall@Top5%={row.recall_top_5pct:.3f}"
        )

    lines.extend(
        [
            "",
            "### Notes on rare-event evaluation",
            "",
            "- PR-AUC is expected to be small because the failure base rate "
            "is very low.",
            "- Confusion matrices use top-share thresholds (Top 1% and Top 5%) rather "
            "than a fixed 0.5 threshold.",
            "",
            "Artifacts: `bld/06_tables/table_model_performance.csv` and "
            "`bld/05_metrics/metrics_models.json`",
            "",
        ]
    )
    return "\n".join(lines)


def _format_crisis_performance(df: pd.DataFrame) -> str:
    """Format crisis-window performance into markdown grouped by period.

    Args:
        df: Crisis metrics table.

    Returns:
        Markdown section.
    """
    if df.empty:
        return "## Crisis Performance (by window)\n\n_Not available yet._\n"

    needed = {"model", "period", "roc_auc", "pr_auc", "recall_top_5pct"}
    missing = needed.difference(df.columns)
    if missing:
        miss = ", ".join(sorted(missing))
        return (
            "## Crisis Performance (by window)\n\n"
            f"_Missing required columns: [{miss}]_\n"
        )

    df2 = df.copy()
    for col in ("roc_auc", "pr_auc", "recall_top_5pct"):
        df2[col] = pd.to_numeric(df2[col], errors="coerce")

    lines: list[str] = [
        "## Crisis Performance (by window)",
        "",
        "Metrics are computed separately for each crisis window and for a non-crisis "
        "baseline.",
        "",
    ]

    periods = sorted(df2["period"].dropna().astype(str).unique().tolist())
    for period in periods:
        dfi = df2.loc[df2["period"].astype(str) == period].copy()
        dfi = dfi.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=False)

        lines.extend([f"### {period}", ""])
        if dfi.empty:
            lines.extend(["_Not available yet._", ""])
            continue

        best = dfi.iloc[0]
        start_year = best["start_year"] if "start_year" in dfi.columns else pd.NA
        end_year = best["end_year"] if "end_year" in dfi.columns else pd.NA

        if pd.notna(start_year) and pd.notna(end_year):
            lines.extend([f"Window: {int(start_year)}-{int(end_year)}", ""])

        lines.extend(
            [
                (
                    f"- Best model by ROC-AUC: **{best['model']}** "
                    f"(ROC-AUC={best['roc_auc']:.3f}, PR-AUC={best['pr_auc']:.5f}, "
                    f"Recall@Top5%={best['recall_top_5pct']:.3f})"
                ),
                "",
                "Top models (by ROC-AUC):",
                "",
            ]
        )

        top_n = min(3, len(dfi))
        lines.extend(
            [
                (
                    f"- **{row.model}** - ROC-AUC={row.roc_auc:.3f}, "
                    f"PR-AUC={row.pr_auc:.5f}, "
                    f"Recall@Top5%={row.recall_top_5pct:.3f}"
                )
                for row in dfi.head(top_n).itertuples(index=False)
            ]
        )
        lines.append("")

    lines.extend(
        [
            "Artifacts: `bld/06_tables/table_crisis.csv` and "
            "`bld/05_metrics/metrics_by_crisis.csv`",
            "",
        ]
    )
    return "\n".join(lines)


def _format_time_series_section(df: pd.DataFrame) -> str:
    """Format yearly performance diagnostics into markdown.

    Args:
        df: Yearly metrics table.

    Returns:
        Markdown section.
    """
    if df.empty:
        return "## Time-Series Performance\n\n_Not available yet._\n"

    needed = {"model", "year", "roc_auc", "pr_auc", "n_failures"}
    missing = needed.difference(df.columns)
    if missing:
        miss = ", ".join(sorted(missing))
        return f"## Time-Series Performance\n\n_Missing required columns: [{miss}]_\n"

    df2 = df.copy()
    df2["year"] = pd.to_numeric(df2["year"], errors="coerce")
    df2["roc_auc"] = pd.to_numeric(df2["roc_auc"], errors="coerce")
    df2["pr_auc"] = pd.to_numeric(df2["pr_auc"], errors="coerce")
    df2["n_failures"] = pd.to_numeric(df2["n_failures"], errors="coerce")

    years_min = int(df2["year"].min())
    years_max = int(df2["year"].max())

    fail_by_year = df2[["year", "n_failures"]].drop_duplicates().sort_values("year")
    zero_fail_years = fail_by_year.loc[fail_by_year["n_failures"] == 0, "year"].tolist()
    nan_years = (
        df2.loc[df2["roc_auc"].isna(), ["year"]]
        .drop_duplicates()
        .sort_values("year")["year"]
        .tolist()
    )

    lines: list[str] = [
        "## Time-Series Performance",
        "",
        (
            f"Yearly evaluation is computed for each model from "
            f"{years_min} to {years_max}."
        ),
        "",
        "**Note on yearly metrics:** Failures are extremely rare, so some years "
        "contain no failures or very few failures. In those cases ROC-AUC and "
        "PR-AUC may be undefined (NaN). Year-by-year estimates are noisy; "
        "crisis-window "
        "aggregates and multi-failure years carry more weight.",
        "",
    ]

    if zero_fail_years:
        lines.append(
            "- Years with **0 failures**: "
            + ", ".join(str(int(y)) for y in zero_fail_years)
        )
    else:
        lines.append("- Years with **0 failures**: none")

    if nan_years:
        lines.append(
            "- Years with **NaN ROC-AUC**: " + ", ".join(str(int(y)) for y in nan_years)
        )
    else:
        lines.append("- Years with **NaN ROC-AUC**: none")

    lines.extend(
        [
            "",
            "Artifacts: `bld/05_metrics/metrics_by_year.csv`, "
            "`bld/07_figures/roc_auc_by_year_classical.png`, "
            "`bld/07_figures/roc_auc_by_year_trained.png`, "
            "`bld/07_figures/pr_auc_by_year_classical.png`, and "
            "`bld/07_figures/pr_auc_by_year_trained.png`",
            "",
        ]
    )
    return "\n".join(lines)


def _format_figures_index(figures_dir: Path) -> str:
    """List produced figures under bld/07_figures in markdown.

    Args:
        figures_dir: Directory containing figures.

    Returns:
        Markdown section.
    """
    if not figures_dir.exists():
        return "## Figures\n\n_Not available yet._\n"

    pngs = sorted(figures_dir.glob("*.png"))
    if not pngs:
        return "## Figures\n\n_No PNG figures found in `bld/07_figures/`._\n"

    lines: list[str] = ["## Figures", ""]
    for p in pngs:
        rel = Path("bld") / "07_figures" / p.name
        lines.append(f"- `{rel.as_posix()}`")
    lines.append("")
    return "\n".join(lines)


def build_report_markdown(
    *,
    cleaning: dict[str, Any],
    validation: dict[str, Any],
    label: dict[str, Any],
    overall_performance: pd.DataFrame,
    crisis_performance: pd.DataFrame,
    yearly_metrics: pd.DataFrame,
    figures_dir: Path,
) -> str:
    """Build the complete build-report markdown file.

    Args:
        cleaning: Cleaning report JSON content.
        validation: Validation report JSON content.
        label: Label report JSON content.
        overall_performance: Overall performance table.
        crisis_performance: Crisis performance table.
        yearly_metrics: Yearly metrics table.
        figures_dir: Directory containing generated figures.

    Returns:
        Markdown content for `bld/08_report/build_report.md`.
    """
    header = (
        "# Build Report\n\n"
        "This file is generated by `pixi run pytask` and summarizes "
        "pipeline outputs.\n\n"
    )

    failure_definition = (
        "## Failure Definition (Locked)\n\n"
        "We define corporate failure using Compustat North America deletion data:\n"
        "- `dlrsn` (Research Company Reason for Deletion)\n"
        "- `dldte` (Deletion Date)\n\n"
        "Failure is defined as `dlrsn` in {02, 03} corresponding to Bankruptcy and "
        "Liquidation, and the deletion date occurs strictly after `datadate` and "
        "within the next 12 months.\n\n"
    )

    return (
        header
        + _format_repro_section()
        + _format_outputs_index()
        + failure_definition
        + _format_model_specifications()
        + _format_overall_performance(overall_performance)
        + _format_crisis_performance(crisis_performance)
        + _format_time_series_section(yearly_metrics)
        + _format_figures_index(figures_dir)
        + _format_kv_block("Cleaning Summary", cleaning)
        + _format_kv_block("Validation Summary", validation)
        + _format_kv_block("Label Summary", label)
    )
