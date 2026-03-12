from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_PERIOD_LABELS: dict[str, str] = {
    "non_crisis": "Non-crisis",
    "baseline": "Baseline",
    "gfc_2008_2009": "GFC (2008-2009)",
    "gfc": "GFC (2008-2009)",
    "covid_2020_2021": "COVID (2020-2021)",
    "covid": "COVID (2020-2021)",
}

_PREFERRED_PERIOD_ORDER: tuple[str, ...] = (
    "non_crisis",
    "baseline",
    "gfc_2008_2009",
    "gfc",
    "covid_2020_2021",
    "covid",
)

_PREFERRED_MODEL_ORDER: tuple[str, ...] = (
    "ohlson",
    "zmijewski",
    "altman",
    "neural_network",
    "probit",
    "logit",
)

_MODEL_LABELS: dict[str, str] = {
    "altman": "Altman",
    "ohlson": "Ohlson",
    "zmijewski": "Zmijewski",
    "logit": "Logit",
    "probit": "Probit",
    "neural_network": "Neural network",
}


def _missing_required_columns(df: pd.DataFrame, required: tuple[str, ...]) -> list[str]:
    """Return missing required columns."""
    return sorted(set(required).difference(df.columns))


def _sort_period_columns(columns: list[str]) -> list[str]:
    """Return period columns in a presentation-friendly order."""
    preferred_present = [col for col in _PREFERRED_PERIOD_ORDER if col in columns]
    remaining = sorted(col for col in columns if col not in preferred_present)
    return preferred_present + remaining


def _sort_model_index(index: list[str]) -> list[str]:
    """Return model names in a presentation-friendly order."""
    preferred_present = [model for model in _PREFERRED_MODEL_ORDER if model in index]
    remaining = sorted(model for model in index if model not in preferred_present)
    return preferred_present + remaining


def _format_period_label(period: str) -> str:
    """Return a readable display label for a period."""
    return _PERIOD_LABELS.get(period, period.replace("_", " ").title())


def _format_model_label(model: str) -> str:
    """Return a readable display label for a model."""
    return _MODEL_LABELS.get(model, model.replace("_", " ").title())


def _prepare_period_pivot(df: pd.DataFrame, *, metric_col: str) -> pd.DataFrame:
    """Return a model-by-period pivot table for the requested metric."""
    missing = _missing_required_columns(df, ("period", "model", metric_col))
    if missing:
        msg = f"Missing required columns: {missing}"
        raise ValueError(msg)

    df2 = df[["period", "model", metric_col]].copy()
    df2["period"] = df2["period"].astype(str)
    df2["model"] = df2["model"].astype(str)
    df2[metric_col] = pd.to_numeric(df2[metric_col], errors="coerce")
    df2 = df2.dropna(subset=[metric_col])

    pivot = df2.pivot_table(
        index="model",
        columns="period",
        values=metric_col,
        aggfunc="mean",
    )

    ordered_cols = _sort_period_columns(list(pivot.columns))
    ordered_index = _sort_model_index(list(pivot.index))

    pivot = pivot.reindex(index=ordered_index, columns=ordered_cols)
    pivot.index = [_format_model_label(model) for model in pivot.index]
    return pivot


def _rename_period_columns(pivot: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with readable period column labels."""
    renamed = {column: _format_period_label(str(column)) for column in pivot.columns}
    return pivot.rename(columns=renamed)


def _drop_all_zero_columns(pivot: pd.DataFrame) -> pd.DataFrame:
    """Drop period columns that are entirely zero."""
    keep_cols = [
        col
        for col in pivot.columns
        if pd.to_numeric(pivot[col], errors="coerce").fillna(0).abs().sum() > 0
    ]
    return pivot[keep_cols]


def _save_grouped_bar_plot(
    pivot: pd.DataFrame,
    *,
    title: str,
    ylabel: str,
    out_path: Path,
    ylim: tuple[float, float] | None,
) -> None:
    """Save a grouped vertical bar plot from a pivot table."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plot_data = _rename_period_columns(pivot)
    plot_data = _drop_all_zero_columns(plot_data)

    fig, ax = plt.subplots(figsize=(12.0, 6.4))
    plot_data.plot(kind="bar", ax=ax, width=0.78)

    ax.set_title(title, pad=12)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(axis="y", linestyle="-", linewidth=0.5, alpha=0.30)
    ax.tick_params(axis="x", rotation=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(title="Period", frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_crisis_roc_auc(crisis_table: pd.DataFrame, out_path: Path) -> None:
    """Plot ROC-AUC by model across baseline and crisis periods.

    Args:
        crisis_table: Crisis metrics table with columns "period", "model",
            and "roc_auc".
        out_path: Output PNG path.
    """
    pivot = _prepare_period_pivot(crisis_table, metric_col="roc_auc")
    _save_grouped_bar_plot(
        pivot,
        title="ROC-AUC by period",
        ylabel="ROC-AUC",
        out_path=out_path,
        ylim=(0.0, 1.0),
    )


def plot_crisis_recall_top5(crisis_table: pd.DataFrame, out_path: Path) -> None:
    """Plot Recall@Top-5% by model across baseline and crisis periods.

    Args:
        crisis_table: Crisis metrics table with columns "period", "model",
            and "recall_top_5pct".
        out_path: Output PNG path.
    """
    pivot = _prepare_period_pivot(crisis_table, metric_col="recall_top_5pct")
    _save_grouped_bar_plot(
        pivot,
        title="Recall@Top-5% by period",
        ylabel="Recall@Top-5%",
        out_path=out_path,
        ylim=(0.0, 0.25),
    )
