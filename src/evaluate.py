"""Evaluation helpers: AUC, Gini, KS and decile rank ordering."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def gini_from_auc(auc: float) -> float:
    """Gini coefficient as a percentage (benchmark in the brief: 37.9)."""
    return (2 * auc - 1) * 100


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov statistic: max separation of TPR and FPR."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def evaluate_scores(y_true, y_score) -> dict:
    auc = roc_auc_score(y_true, y_score)
    return {"auc": float(auc), "gini_pct": float(gini_from_auc(auc)),
            "ks": ks_statistic(y_true, y_score)}


def decile_rank_ordering(y_true, y_score) -> pd.DataFrame:
    """Decile table, worst (highest predicted risk) decile first.

    Ties are broken by rank so every decile has an equal customer count.
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "score": np.asarray(y_score)})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, 10, labels=range(1, 11)).astype(int)
    total_bad = df["y"].sum()
    table = df.groupby("decile").agg(
        customers=("y", "size"), bad_count=("y", "sum"),
        score_min=("score", "min"), score_max=("score", "max"),
    ).reset_index()
    table["bad_rate_pct"] = (table["bad_count"] / table["customers"] * 100).round(2)
    table["cum_bad_capture_pct"] = (
        table["bad_count"].cumsum() / total_bad * 100).round(2)
    table["cum_customers_pct"] = (
        table["customers"].cumsum() / len(df) * 100).round(1)
    return table
