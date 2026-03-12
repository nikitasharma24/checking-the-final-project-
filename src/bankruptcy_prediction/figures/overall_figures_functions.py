from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _missing_required_columns(df: pd.DataFrame, required: tuple[str, ...]) -> list[str]:
    """Return missing required columns."""
    return sorted(set(required).difference(df.columns))


def _prepare_model_series(df: pd.DataFrame, *, metric_col: str) -> pd.Series:
    """Return a metric series indexed by model and sorted descending."""
    missing = _missing_required_columns(df, ("model", metric_col))
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    data = df[["model", metric_col]].copy()
    data["model"] = data["model"].astype(str)
    data[metric_col] = pd.to_numeric(data[metric_col], errors="coerce")
    data = data.dropna(subset=[metric_col]).sort_values(metric_col, ascending=False)

    return data.set_index("model")[metric_col]


def _save_bar_plot(
    series: pd.Series,
    *,
    title: str,
    ylabel: str,
    out_path: Path,
    ylim: tuple[float, float] | None,
) -> None:
    """Save a bar chart from a model-indexed series."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    ax.bar(series.index, series.values, width=0.82)

    ax.set_title(title, pad=12)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(axis="y", linestyle="-", linewidth=0.5, alpha=0.30)
    ax.tick_params(axis="x", rotation=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_overall_roc_auc(performance_table: pd.DataFrame, out_path: Path) -> None:
    """Plot overall ROC-AUC by model.

    Args:
        performance_table: Performance table with columns "model" and "roc_auc".
        out_path: Output PNG path.
    """
    series = _prepare_model_series(performance_table, metric_col="roc_auc")
    _save_bar_plot(
        series,
        title="Overall ROC-AUC by model",
        ylabel="ROC-AUC",
        out_path=out_path,
        ylim=(0.0, 1.0),
    )


def plot_overall_pr_auc(performance_table: pd.DataFrame, out_path: Path) -> None:
    """Plot overall PR-AUC by model.

    Args:
        performance_table: Performance table with columns "model" and "pr_auc".
        out_path: Output PNG path.
    """
    series = _prepare_model_series(performance_table, metric_col="pr_auc")
    _save_bar_plot(
        series,
        title="Overall PR-AUC by model",
        ylabel="PR-AUC",
        out_path=out_path,
        ylim=None,
    )


def plot_overall_recall_top5(performance_table: pd.DataFrame, out_path: Path) -> None:
    """Plot overall Recall@Top-5% by model.

    Args:
        performance_table: Performance table with columns "model" and
            "recall_top_5pct".
        out_path: Output PNG path.
    """
    series = _prepare_model_series(performance_table, metric_col="recall_top_5pct")
    _save_bar_plot(
        series,
        title="Overall Recall@Top-5% by model",
        ylabel="Recall (Top 5%)",
        out_path=out_path,
        ylim=(0.0, 1.0),
    )
