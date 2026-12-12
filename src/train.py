"""Train and compare credit-risk models; save the best model + reports.

Usage:  python src/train.py

Method (small sample: 1,000 customers, 33 bads = 3.3%):
- Stratified 80/20 train/test split for a final hold-out check.
- 5-fold stratified cross-validation (out-of-fold predictions) on the
  full data for model selection, because a single 200-row test set holds
  only ~7 bads and is too noisy to rank models on its own.
- Models: Logistic Regression, Random Forest, HistGradientBoosting.
  Class imbalance handled with class_weight='balanced' (LR/RF) and
  sample weights (HGB). random_state fixed at 42 everywhere.
- Best model by out-of-fold Gini is refit on all data and saved.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import PROJECT_ROOT, load_all          # noqa: E402
from evaluate import decile_rank_ordering, evaluate_scores  # noqa: E402
from feature_engineering import build_feature_matrix    # noqa: E402

RANDOM_STATE = 42
BENCHMARK_GINI = 37.9


def make_models() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=2000, C=0.1,
                random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=500, max_depth=6, min_samples_leaf=10,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=3,
            min_samples_leaf=20, l2_regularization=1.0,
            random_state=RANDOM_STATE),
    }


def _fit_with_weights(name, model, X, y):
    """HGB has no class_weight; pass balanced sample weights instead."""
    if name == "Hist Gradient Boosting":
        w = np.where(y == 1, len(y) / (2 * y.sum()),
                     len(y) / (2 * (len(y) - y.sum())))
        model.fit(X, y, sample_weight=w)
    else:
        model.fit(X, y)
    return model


def main() -> dict:
    acc, enq, dem = load_all()
    X = build_feature_matrix(acc, enq, dem)
    (PROJECT_ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    X.to_csv(PROJECT_ROOT / "data" / "processed" / "feature_matrix.csv",
             index=False)

    feature_cols = [c for c in X.columns if c not in ("customer_no", "Bad_label")]
    Xf, y = X[feature_cols], X["Bad_label"].astype(int)
    print(f"Feature matrix: {X.shape[0]} customers x {len(feature_cols)} features; "
          f"bad rate {y.mean() * 100:.2f}% ({y.sum()} bads)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        Xf, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results, oof_scores = {}, {}
    for name, model in make_models().items():
        # Out-of-fold scores on full data (model selection).
        if name == "Hist Gradient Boosting":
            oof = np.zeros(len(y))
            for tr_idx, va_idx in cv.split(Xf, y):
                m = make_models()[name]
                _fit_with_weights(name, m, Xf.iloc[tr_idx], y.iloc[tr_idx])
                oof[va_idx] = m.predict_proba(Xf.iloc[va_idx])[:, 1]
        else:
            oof = cross_val_predict(model, Xf, y, cv=cv,
                                    method="predict_proba")[:, 1]
        oof_scores[name] = oof
        # Hold-out check.
        holdout = _fit_with_weights(name, make_models()[name], X_tr, y_tr)
        test_scores = holdout.predict_proba(X_te)[:, 1]
        results[name] = {
            "oof": evaluate_scores(y, oof),
            "test": evaluate_scores(y_te, test_scores),
        }
        r = results[name]
        print(f"{name:24s} OOF AUC {r['oof']['auc']:.4f} "
              f"Gini {r['oof']['gini_pct']:.1f} KS {r['oof']['ks']:.3f} | "
              f"Test AUC {r['test']['auc']:.4f} "
              f"Gini {r['test']['gini_pct']:.1f} KS {r['test']['ks']:.3f}")

    best_name = max(results, key=lambda n: results[n]["oof"]["gini_pct"])
    print(f"\nBest model by OOF Gini: {best_name} "
          f"(benchmark Gini {BENCHMARK_GINI})")

    # Refit best on all data and save.
    best_model = _fit_with_weights(best_name, make_models()[best_name], Xf, y)
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    with open(models_dir / "credit_risk_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    medians = Xf.median(numeric_only=True).fillna(0).to_dict()
    # Risk bands from out-of-fold score deciles of the best model:
    # High = worst decile, Medium = next two deciles, Low = rest.
    oof_best = oof_scores[best_name]
    thresholds = {"medium_min": float(np.quantile(oof_best, 0.70)),
                  "high_min": float(np.quantile(oof_best, 0.90))}
    with open(models_dir / "feature_columns.json", "w") as f:
        json.dump({"model_name": best_name, "feature_columns": feature_cols,
                   "feature_medians": {k: float(v) for k, v in medians.items()},
                   "risk_band_thresholds": thresholds},
                  f, indent=2)

    # Decile rank ordering on out-of-fold scores of the best model.
    deciles = decile_rank_ordering(y, oof_scores[best_name])
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    deciles.to_csv(reports_dir / "decile_rank_ordering.csv", index=False)
    print("\nDecile rank ordering (OOF, worst first):")
    print(deciles.to_string(index=False))

    # Feature gain: impurity importance where available, else permutation.
    fitted = best_model[-1] if isinstance(best_model, Pipeline) else best_model
    if hasattr(fitted, "feature_importances_"):
        gain = pd.DataFrame({"feature": feature_cols,
                             "gain": fitted.feature_importances_})
        gain["method"] = "impurity importance"
    else:
        perm = permutation_importance(
            best_model, Xf, y, n_repeats=5, random_state=RANDOM_STATE,
            scoring="roc_auc")
        gain = pd.DataFrame({"feature": feature_cols,
                             "gain": perm.importances_mean})
        gain["method"] = "permutation importance (AUC drop)"
    gain = gain.sort_values("gain", ascending=False).reset_index(drop=True)
    gain.to_csv(reports_dir / "feature_gain.csv", index=False)
    print("\nTop 15 features by gain:")
    print(gain.head(15).to_string(index=False))

    # Hold-out confusion matrix / report at 0.5 threshold for the best model.
    holdout_best = _fit_with_weights(best_name, make_models()[best_name], X_tr, y_tr)
    y_pred = holdout_best.predict(X_te)
    print("\nHold-out confusion matrix (threshold 0.5):")
    print(confusion_matrix(y_te, y_pred))
    print(classification_report(y_te, y_pred, digits=3, zero_division=0))

    summary = {"best_model": best_name, "results": results,
               "n_customers": int(len(y)), "n_bad": int(y.sum()),
               "bad_rate_pct": float(y.mean() * 100),
               "n_features": len(feature_cols),
               "benchmark_gini": BENCHMARK_GINI}
    with open(reports_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    main()
