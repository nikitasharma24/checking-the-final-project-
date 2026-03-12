from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

_CLASSICAL_MODELS: tuple[str, ...] = ("altman", "ohlson", "zmijewski")
_TRAINED_MODELS: tuple[str, ...] = ("logit", "probit", "neural_network")


def _require_columns(df: pd.DataFrame, required: tuple[str, ...]) -> None:
    """Ensure required columns exist in df."""
    missing = sorted(set(required).difference(df.columns))
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)


def _shade_crisis_windows(ax: Any, crisis_windows: dict[str, tuple[int, int]]) -> None:
    """Shade crisis windows as vertical bands."""
    for start, end in crisis_windows.values():
        ax.axvspan(start - 0.5, end + 0.5, alpha=0.08, zorder=0)


def _style_for_model(model: str) -> dict[str, Any]:
    """Return line style for a model."""
    if model in _CLASSICAL_MODELS:
        return {"linewidth": 2.2, "alpha": 0.95, "zorder": 3}
    return {"linewidth": 1.8, "alpha": 0.85, "zorder": 2}


def _prepare_time_pivot(df: pd.DataFrame, *, metric_col: str) -> pd.DataFrame:
    """Return year x model pivot table for the requested metric."""
    _require_columns(df, ("year", "model", metric_col))

    df2 = df[["year", "model", metric_col]].copy()
    df2["year"] = pd.to_numeric(df2["year"], errors="coerce")
    df2["model"] = df2["model"].astype(str)
    df2[metric_col] = pd.to_numeric(df2[metric_col], errors="coerce")

    df2 = df2.dropna(subset=["year"])
    df2["year"] = df2["year"].astype(int)

    pivot = df2.pivot_table(
        index="year",
        columns="model",
        values=metric_col,
        aggfunc="mean",
    )

    return pivot.sort_index()


def _smooth_for_plot(pivot: pd.DataFrame) -> pd.DataFrame:
    """Return a two-year rolling mean for visualization."""
    return pivot.rolling(window=2, min_periods=1).mean()


def _set_x_ticks(ax: Any, years: pd.Index) -> None:
    """Set readable two-year x-axis ticks."""
    years_list = [int(year) for year in years.tolist()]
    if not years_list:
        return

    start = min(years_list)
    end = max(years_list)
    ticks = list(range(start, end + 1, 2))
    if end not in ticks:
        ticks.append(end)

    ax.set_xticks(sorted(set(ticks)))


def _family_columns(
    pivot: pd.DataFrame,
    family_models: tuple[str, ...],
) -> list[str]:
    """Return ordered columns that belong to one model family."""
    return [model for model in family_models if model in pivot.columns]


def _save_family_plot(
    pivot: pd.DataFrame,
    *,
    family_models: tuple[str, ...],
    title: str,
    ylabel: str,
    out_path: Path,
    crisis_windows: dict[str, tuple[int, int]] | None,
    ylim: tuple[float, float] | None,
) -> None:
    """Save a time-series plot for one model family."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    columns = _family_columns(pivot, family_models)
    if not columns:
        msg = f"No matching model columns found for {family_models}."
        raise ValueError(msg)

    plot_data = _smooth_for_plot(pivot[columns])

    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    for model in plot_data.columns:
        style = _style_for_model(model)
        ax.plot(
            plot_data.index,
            plot_data[model],
            label=model,
            linewidth=style["linewidth"],
            alpha=style["alpha"],
            zorder=style["zorder"],
        )

    ax.set_title(title)
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)

    if ylim is not None:
        ax.set_ylim(*ylim)

    if crisis_windows:
        _shade_crisis_windows(ax, crisis_windows)

    _set_x_ticks(ax, plot_data.index)

    ax.legend(
        title="Model",
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=True,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_auc_by_year_classical(
    yearly_metrics: pd.DataFrame,
    *,
    out_path: Path,
    crisis_windows: dict[str, tuple[int, int]] | None = None,
) -> None:
    """Plot yearly ROC-AUC for classical accounting models.

    Args:
        yearly_metrics: Yearly metrics table with columns "year", "model",
            and "roc_auc".
        out_path: Output PNG path.
        crisis_windows: Optional mapping of crisis name to
            (start_year, end_year).

    Returns:
        None.
    """
    pivot = _prepare_time_pivot(yearly_metrics, metric_col="roc_auc")
    _save_family_plot(
        pivot,
        family_models=_CLASSICAL_MODELS,
        title="ROC-AUC by year: classical models",
        ylabel="ROC-AUC",
        out_path=out_path,
        crisis_windows=crisis_windows,
        ylim=(0.0, 1.0),
    )


def plot_roc_auc_by_year_trained(
    yearly_metrics: pd.DataFrame,
    *,
    out_path: Path,
    crisis_windows: dict[str, tuple[int, int]] | None = None,
) -> None:
    """Plot yearly ROC-AUC for trained baseline models.

    Args:
        yearly_metrics: Yearly metrics table with columns "year", "model",
            and "roc_auc".
        out_path: Output PNG path.
        crisis_windows: Optional mapping of crisis name to
            (start_year, end_year).

    Returns:
        None.
    """
    pivot = _prepare_time_pivot(yearly_metrics, metric_col="roc_auc")
    _save_family_plot(
        pivot,
        family_models=_TRAINED_MODELS,
        title="ROC-AUC by year: trained models",
        ylabel="ROC-AUC",
        out_path=out_path,
        crisis_windows=crisis_windows,
        ylim=(0.0, 1.0),
    )


def plot_pr_auc_by_year_classical(
    yearly_metrics: pd.DataFrame,
    *,
    out_path: Path,
    crisis_windows: dict[str, tuple[int, int]] | None = None,
) -> None:
    """Plot yearly PR-AUC for classical accounting models.

    Args:
        yearly_metrics: Yearly metrics table with columns "year", "model",
            and "pr_auc".
        out_path: Output PNG path.
        crisis_windows: Optional mapping of crisis name to
            (start_year, end_year).

    Returns:
        None.
    """
    pivot = _prepare_time_pivot(yearly_metrics, metric_col="pr_auc")
    _save_family_plot(
        pivot,
        family_models=_CLASSICAL_MODELS,
        title="PR-AUC by year: classical models",
        ylabel="PR-AUC",
        out_path=out_path,
        crisis_windows=crisis_windows,
        ylim=None,
    )


def plot_pr_auc_by_year_trained(
    yearly_metrics: pd.DataFrame,
    *,
    out_path: Path,
    crisis_windows: dict[str, tuple[int, int]] | None = None,
) -> None:
    """Plot yearly PR-AUC for trained baseline models.

    Args:
        yearly_metrics: Yearly metrics table with columns "year", "model",
            and "pr_auc".
        out_path: Output PNG path.
        crisis_windows: Optional mapping of crisis name to
            (start_year, end_year).

    Returns:
        None.
    """
    pivot = _prepare_time_pivot(yearly_metrics, metric_col="pr_auc")
    _save_family_plot(
        pivot,
        family_models=_TRAINED_MODELS,
        title="PR-AUC by year: trained models",
        ylabel="PR-AUC",
        out_path=out_path,
        crisis_windows=crisis_windows,
        ylim=None,
    )
