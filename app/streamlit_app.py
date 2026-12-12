"""Streamlit app: Bank GoodCredit credit-risk scoring.

Run from the project root:  streamlit run app/streamlit_app.py

Two ways to score:
1. Manual form - enter the top model features (defaults are the training
   medians; every other feature is filled with its training median).
2. Batch CSV upload - upload a CSV with the feature-matrix columns
   (see data/processed/feature_matrix.csv) and download scored results.

Output: predicted probability of Bad (30 DPD+), Good/Bad classification
at the 0.5 threshold, and a Low/Medium/High risk band. Bands come from
the out-of-fold score deciles (High = worst decile) because the model is
trained with balanced class weights, so raw scores are not calibrated
to the 3.3% population bad rate.
"""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@st.cache_resource
def load_artifacts():
    with open(PROJECT_ROOT / "models" / "feature_columns.json") as f:
        meta = json.load(f)
    try:
        with open(PROJECT_ROOT / "models" / "credit_risk_model.pkl", "rb") as f:
            model = pickle.load(f)
        # smoke-test the unpickled model (catches sklearn version mismatch)
        model.predict_proba(pd.DataFrame(
            [[meta["feature_medians"].get(c, 0) for c in meta["feature_columns"]]],
            columns=meta["feature_columns"]))
    except Exception:
        # Pickle was trained under a different scikit-learn version:
        # retrain the identical pipeline from the feature matrix instead.
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        frame = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "feature_matrix.csv")
        X = frame[meta["feature_columns"]]
        y = frame["Bad_label"]
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=500, max_depth=6, min_samples_leaf=10,
                class_weight="balanced_subsample",
                random_state=42, n_jobs=-1)),
        ])
        model.fit(X, y)
    return model, meta


def risk_band(prob: float, thresholds: dict) -> str:
    if prob >= thresholds["high_min"]:
        return "High"
    if prob >= thresholds["medium_min"]:
        return "Medium"
    return "Low"


def score_frame(model, meta, frame: pd.DataFrame) -> pd.DataFrame:
    cols = meta["feature_columns"]
    X = frame.reindex(columns=cols)
    for c in cols:  # fill anything missing with the training median
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(
            meta["feature_medians"].get(c, 0))
    probs = model.predict_proba(X)[:, 1]
    out = frame.copy()
    out["prob_bad"] = probs.round(4)
    out["prediction"] = ["Bad" if p >= 0.5 else "Good" for p in probs]
    out["risk_band"] = [risk_band(p, meta["risk_band_thresholds"])
                        for p in probs]
    return out


# Top features by gain (reports/feature_gain.csv) shown in the manual form.
FORM_FEATURES = [
    "log1p_feature_7", "log1p_feature_35", "days_entry_to_open",
    "days_feature2_to_open", "feature_30", "log1p_feature_52",
    "existing_relationship_months", "bureau_score_like_feature_3",
    "age_at_open", "feature_40", "feature_1_Golf Card",
    "has_enquiry_history", "count_enquiry_recency_365",
    "Ratio_currbalance_creditlimit",
]


def main():
    st.set_page_config(page_title="Bank GoodCredit - Credit Risk Scoring",
                       layout="centered")
    st.title("Bank GoodCredit — Credit Risk Scoring")
    st.write(
        "Predicts the probability that a current credit-card customer is "
        "**Bad** (30+ days past due) vs **Good**, using the trained "
        "Random Forest model (out-of-fold Gini 38.1; benchmark 37.9). "
        "Trained on a 1,000-customer sample with a 3.3% bad rate, so "
        "treat scores as indicative, not production-grade.")

    model, meta = load_artifacts()
    st.caption(f"Model: {meta['model_name']} | "
               f"{len(meta['feature_columns'])} features")

    tab_form, tab_batch = st.tabs(["Score one customer", "Batch CSV upload"])

    with tab_form:
        st.subheader("Customer details (top model features)")
        st.caption("Defaults are training medians. log1p_ fields are "
                   "log(1 + value) of income/salary/limit-like amounts.")
        values = {}
        cols_ui = st.columns(2)
        for i, feat in enumerate(FORM_FEATURES):
            default = float(meta["feature_medians"].get(feat, 0))
            with cols_ui[i % 2]:
                values[feat] = st.number_input(feat, value=default,
                                               format="%.4f")
        if st.button("Predict credit risk"):
            row = pd.DataFrame([values])
            result = score_frame(model, meta, row).iloc[0]
            st.metric("Probability of Bad (30 DPD+)",
                      f"{result['prob_bad']:.1%}")
            st.write(f"**Classification (0.5 threshold):** "
                     f"{result['prediction']}")
            st.write(f"**Risk band:** {result['risk_band']}")

    with tab_batch:
        st.subheader("Batch scoring")
        st.caption("Upload a CSV with the feature-matrix columns "
                   "(data/processed/feature_matrix.csv is the template). "
                   "Missing columns are filled with training medians.")
        uploaded = st.file_uploader("Feature CSV", type="csv")
        if uploaded is not None:
            frame = pd.read_csv(uploaded)
            scored = score_frame(model, meta, frame)
            st.dataframe(scored[["prob_bad", "prediction", "risk_band"]]
                         .join(scored.drop(columns=["prob_bad", "prediction",
                                                    "risk_band"],
                                           errors="ignore")))
            st.download_button(
                "Download scored CSV",
                scored.to_csv(index=False).encode(),
                file_name="scored_customers.csv", mime="text/csv")


if __name__ == "__main__":
    main()
