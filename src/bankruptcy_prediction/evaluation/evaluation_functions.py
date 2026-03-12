from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from bankruptcy_prediction.config import EVAL_TOP_SHARES


def _as_float_series(sr: pd.Series) -> pd.Series:
    """Coerce a Series to float with invalid values set to NA."""
    return pd.to_numeric(sr, errors="coerce").astype("float64")


def _as_int_series(sr: pd.Series) -> pd.Series:
    """Coerce a Series to int with invalid values set to NA."""
    return pd.to_numeric(sr, errors="coerce").astype("Int64")


def _top_share_key(top_share: float) -> str:
    """Return the standardized metric suffix for a top-share threshold."""
    return f"top_{round(top_share * 100)}pct"


def _threshold_for_top_share(scores: np.ndarray, top_share: float) -> float:
    """Return the score threshold selecting approximately the top-share fraction."""
    n = int(scores.size)
    if n <= 0:
        return float("inf")

    k = int(np.floor(top_share * n))
    if k <= 0:
        return float("inf")

    sorted_scores = np.sort(scores)[::-1]
    return float(sorted_scores[k - 1])


def _confusion_at_top_share(
    y_true: np.ndarray,
    y_score: np.ndarray,
    top_share: float,
) -> dict[str, float]:
    """Compute confusion matrix when predicting the top-share group as positive."""
    n = int(y_true.size)
    if n <= 0:
        return {
            "tn": float("nan"),
            "fp": float("nan"),
            "fn": float("nan"),
            "tp": float("nan"),
        }

    threshold = _threshold_for_top_share(y_score, top_share)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp)}


def _recall_at_top_share(
    y_true: np.ndarray,
    y_score: np.ndarray,
    top_share: float,
) -> float:
    """Compute recall among the top-share highest-score observations."""
    n = int(y_score.size)
    if n <= 0:
        return 0.0

    positives = float(y_true.sum())
    if positives <= 0.0:
        return 0.0

    k = int(np.floor(top_share * n))
    if k <= 0:
        return 0.0

    order = np.argsort(-y_score)
    top_idx = order[:k]
    top_hits = float(y_true[top_idx].sum())
    return float(top_hits / positives)


def evaluate_model(
    y_true: pd.Series,
    y_score: pd.Series,
    *,
    top_shares: tuple[float, ...] = EVAL_TOP_SHARES,
) -> dict[str, Any]:
    """Compute evaluation metrics for a binary outcome and a risk score.

    Metrics are computed on the intersection of non-missing values. If only one
    class is present after filtering, ROC-AUC and PR-AUC are returned as NaN.

    Confusion matrices and recall are computed using top-share thresholds, which
    is more meaningful than a fixed threshold under extreme class imbalance.

    Args:
        y_true: Binary ground-truth indicator (0/1).
        y_score: Continuous score where higher means higher predicted risk.
        top_shares: Fractions used to define the top-share predicted positives.

    Returns:
        Dictionary containing:
            - n_used
            - roc_auc
            - pr_auc
            - recall_top_Xpct for each top share
            - confusion_top_Xpct for each top share (tn, fp, fn, tp)
    """
    y_true_i = _as_int_series(y_true)
    y_score_f = _as_float_series(y_score)

    mask = y_true_i.notna() & y_score_f.notna()
    y_true_clean = y_true_i.loc[mask].astype(int).to_numpy(dtype=int)
    y_score_clean = y_score_f.loc[mask].to_numpy(dtype=float)

    out: dict[str, Any] = {"n_used": int(mask.sum())}

    if out["n_used"] == 0:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
        for share in top_shares:
            key = _top_share_key(share)
            out[f"recall_{key}"] = 0.0
            out[f"confusion_{key}"] = {
                "tn": float("nan"),
                "fp": float("nan"),
                "fn": float("nan"),
                "tp": float("nan"),
            }
        return out

    unique_classes = set(np.unique(y_true_clean).tolist())
    if unique_classes != {0, 1}:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    else:
        out["roc_auc"] = float(roc_auc_score(y_true_clean, y_score_clean))
        out["pr_auc"] = float(average_precision_score(y_true_clean, y_score_clean))

    for share in top_shares:
        key = _top_share_key(share)
        out[f"recall_{key}"] = float(
            _recall_at_top_share(y_true_clean, y_score_clean, share)
        )
        out[f"confusion_{key}"] = _confusion_at_top_share(
            y_true_clean,
            y_score_clean,
            share,
        )

    return out
