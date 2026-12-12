"""Customer-level feature engineering.

Three blocks are built and merged on ``customer_no``:

1. Account / payment-history features aggregated from Cust_Account
   (utilisation, DPD buckets parsed from the 3-character payment-history
   codes, account age, time since last payment, ...).
2. Enquiry features aggregated from Cust_Enquiry (counts, recency
   90/365 days before the observation date ``dt_opened``, amounts).
3. Cleaned demographics/application features from Cust_Demographics
   (PII-like and near-constant / very-high-missing columns dropped with
   documented reasons, categoricals one-hot encoded, skewed money
   fields log-transformed).

Important data limitation (see reports/model_evaluation.md): in the
supplied sample only 8 of the 1,000 demographics customers have account
history and 51 have enquiry history, so bureau features are zero/flagged
for ~94% of customers. The features are still built exactly as briefed so
the pipeline works unchanged on the full bureau extract.
"""
import re

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Demographics cleaning decisions (documented in the EDA notebook / report)
# --------------------------------------------------------------------------
# PII-like / identifier columns: masked PAN-like (20, 47), masked phone-like
# (22, 77), full date of birth (21, 75; age is derived from feature_63),
# free-text designation (38), high-cardinality internal codes (15, 16),
# office-email domain (45), pincode-like fields (29, 44, 66; city is kept
# via feature_28 / feature_43), unparseable field (70).
DROP_PII_OR_ID = ["feature_15", "feature_16", "feature_20", "feature_21",
                  "feature_22", "feature_29", "feature_38", "feature_44",
                  "feature_45", "feature_47", "feature_66", "feature_70",
                  "feature_75", "feature_77"]
# Constant or >90% missing (feature_10 is 100% missing).
DROP_CONSTANT_OR_SPARSE = ["feature_5", "feature_6", "feature_8", "feature_9",
                           "feature_10", "feature_17", "feature_18",
                           "feature_49", "feature_54", "feature_57",
                           "feature_61", "feature_62", "feature_73",
                           "feature_74"]
# >50% missing and redundant with feature_51 (existing-card bank).
DROP_HIGH_MISSING = ["feature_48"]
# Exact duplicates found in EDA: 59==11, 68==34, 69==35.
DROP_DUPLICATES = ["feature_59", "feature_68", "feature_69"]
# Product-code duplicates of feature_1 (card type): 12/13 encode the same
# product (e.g. GO1 == Golf Card, TD1 == Titanium).
DROP_REDUNDANT_CODES = ["feature_12", "feature_13"]

DEMOGRAPHIC_CATEGORICALS = [
    "feature_1", "feature_11", "feature_23", "feature_24", "feature_27",
    "feature_28", "feature_32", "feature_33", "feature_36", "feature_37",
    "feature_43", "feature_46", "feature_50", "feature_51", "feature_58",
    "feature_60", "feature_72", "feature_79",
]
# Skewed money-like fields -> log1p.
LOG_FEATURES = ["feature_7", "feature_35", "feature_52"]


def _clean_category(s: pd.Series, min_count: int = 10) -> pd.Series:
    s = s.astype("object").where(s.notna(), "Missing").astype(str).str.strip()
    s = s.replace({"": "Missing", "nan": "Missing", "None": "Missing"})
    counts = s.value_counts()
    rare = counts[counts < min_count].index
    return s.where(~s.isin(rare), "Other")


def build_demographic_features(dem: pd.DataFrame) -> pd.DataFrame:
    """Clean demographics into a customer-level numeric feature frame."""
    df = dem.copy()
    out = pd.DataFrame({"customer_no": df["customer_no"]})

    # --- derived fields ---------------------------------------------------
    # Age at observation from birth-year-like feature_63 (e.g. '1988-0').
    birth_year = pd.to_numeric(
        df["feature_63"].astype(str).str.extract(r"^(\d{4})")[0], errors="coerce")
    out["age_at_open"] = df["dt_opened"].dt.year - birth_year
    out.loc[(out["age_at_open"] < 18) | (out["age_at_open"] > 90),
            "age_at_open"] = np.nan

    # Days between application entry and account opening.
    out["days_entry_to_open"] = (df["dt_opened"] - df["entry_time"]).dt.days
    # feature_2 is a second application-date-like field (9.7% missing).
    f2 = pd.to_datetime(df["feature_2"], format="%d-%b-%y", errors="coerce")
    out["days_feature2_to_open"] = (df["dt_opened"] - f2).dt.days
    out["feature_2_missing"] = f2.isna().astype(int)

    # feature_53: existing-relationship start date (37.9% missing).
    f53 = pd.to_datetime(df["feature_53"], format="%d-%b-%y", errors="coerce")
    out["existing_relationship_months"] = (
        (df["dt_opened"] - f53).dt.days / 30.44)
    out["feature_53_missing"] = f53.isna().astype(int)

    # feature_3 looks like a bureau score (553-881) with -1 sentinel.
    score = pd.to_numeric(df["feature_3"], errors="coerce")
    out["feature_3_missing"] = (score.isna() | (score < 0)).astype(int)
    out["bureau_score_like_feature_3"] = score.where(score >= 0)

    # feature_39 is a year with 0 sentinel -> years since that year.
    yr = pd.to_numeric(df["feature_39"], errors="coerce")
    out["years_since_feature_39"] = (df["dt_opened"].dt.year - yr).where(yr > 1900)

    # Email domain normalised to upper case (feature_24).
    df["feature_24"] = df["feature_24"].astype("object").str.upper()

    # --- numeric pass-through --------------------------------------------
    drop = (DROP_PII_OR_ID + DROP_CONSTANT_OR_SPARSE + DROP_HIGH_MISSING
            + DROP_DUPLICATES + DROP_REDUNDANT_CODES
            + ["feature_2", "feature_3", "feature_39", "feature_53",
               "feature_63", "dt_opened", "entry_time", "Bad_label"]
            + DEMOGRAPHIC_CATEGORICALS)
    numeric_cols = [c for c in df.columns
                    if c.startswith("feature_") and c not in drop]
    for c in numeric_cols:
        vals = pd.to_numeric(df[c], errors="coerce")
        if c in LOG_FEATURES:
            out[f"log1p_{c}"] = np.log1p(vals.clip(lower=0))
        else:
            out[c] = vals

    # --- categoricals -> one-hot (rare levels grouped) --------------------
    for c in DEMOGRAPHIC_CATEGORICALS:
        cleaned = _clean_category(df[c])
        dummies = pd.get_dummies(cleaned, prefix=c, dtype=float)
        out = pd.concat([out, dummies], axis=1)
    return out


# --------------------------------------------------------------------------
# Account / payment-history features
# --------------------------------------------------------------------------
def parse_payment_history(row) -> list:
    """Parse 3-char DPD codes from paymenthistory1+2.

    The string runs most-recent month first (paymt_str_dt is the latest
    month). Codes: '000'..'900' = days past due, 'STD' = standard/on-time
    (treated as 0 DPD), 'XXX' = no information (excluded), other alpha
    codes (LSS/SUB/DBT...) = special status, counted separately.
    Returns a list of DPD values (float) with np.nan for XXX/special,
    in most-recent-first order.
    """
    text = ""
    for col in ("paymenthistory1", "paymenthistory2"):
        val = row.get(col)
        if pd.notna(val):
            text += str(val).replace('"', "").strip()
    dpds = []
    for i in range(0, len(text) - 2, 3):
        code = text[i:i + 3].upper()
        if code == "STD":
            dpds.append(0.0)
        elif code.isdigit():
            dpds.append(float(code))
        else:  # XXX / LSS / SUB / DBT / ...
            dpds.append(np.nan)
    return dpds


def build_account_features(acc: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Cust_Account to one row per customer."""
    df = acc.drop_duplicates().copy()
    # acct_type 10 is the only type carrying a credit limit in this extract
    # (44% have creditlimit; every other type 0%), so it is treated as the
    # credit-card type. No codebook was supplied for the other types.
    df["is_card"] = (df["acct_type"] == 10).astype(int)
    df["utilisation"] = np.where(
        df["creditlimit"] > 0,
        df["cur_balance_amt"] / df["creditlimit"], np.nan)
    df["balance_to_high_credit"] = np.where(
        df["high_credit_amt"] > 0,
        df["cur_balance_amt"] / df["high_credit_amt"], np.nan)
    df["acct_age_days"] = (df["dt_opened"] - df["opened_dt"]).dt.days
    df["days_since_last_payment"] = (
        df["dt_opened"] - df["last_paymt_dt"]).dt.days
    df["diff_lastpaymt_opened_days"] = (
        df["last_paymt_dt"] - df["opened_dt"]).dt.days
    df["is_closed"] = df["closed_dt"].notna().astype(int)

    ph = df.apply(parse_payment_history, axis=1)
    df["ph_months"] = ph.map(len)
    df["ph_mean_dpd"] = ph.map(
        lambda v: np.nanmean(v) if len(v) and not np.all(np.isnan(v)) else np.nan)
    df["ph_max_dpd"] = ph.map(
        lambda v: np.nanmax(v) if len(v) and not np.all(np.isnan(v)) else np.nan)
    df["ph_share_0_29"] = ph.map(
        lambda v: np.nanmean([(0 <= x <= 29) for x in v if not np.isnan(x)])
        if any(not np.isnan(x) for x in v) else np.nan)
    df["ph_share_30_plus"] = ph.map(
        lambda v: np.nanmean([(x >= 30) for x in v if not np.isnan(x)])
        if any(not np.isnan(x) for x in v) else np.nan)
    # Months since the most recent 30+ DPD month (0 = latest month).
    df["months_last_30_plus"] = ph.map(
        lambda v: next((i for i, x in enumerate(v)
                        if not np.isnan(x) and x >= 30), np.nan))

    g = df.groupby("customer_no")
    out = pd.DataFrame({
        "acct_count": g.size(),
        "acct_card_count": g["is_card"].sum(),
        "acct_type_nunique": g["acct_type"].nunique(),
        "acct_closed_share": g["is_closed"].mean(),
        "acct_age_days_max": g["acct_age_days"].max(),
        "acct_age_days_mean": g["acct_age_days"].mean(),
        "days_since_last_payment_min": g["days_since_last_payment"].min(),
        "total_diff_lastpaymt_opened_dt": g["diff_lastpaymt_opened_days"].sum(),
        "mean_diff_lastpaymt_opened_dt": g["diff_lastpaymt_opened_days"].mean(),
        "total_cur_balance": g["cur_balance_amt"].sum(),
        "max_cur_balance": g["cur_balance_amt"].max(),
        "total_high_credit": g["high_credit_amt"].sum(),
        "total_creditlimit": g["creditlimit"].sum(),
        "amt_past_due_max": g["amt_past_due"].max(),
        "rateofinterest_mean": g["rateofinterest"].mean(),
        "actualpaymentamount_mean": g["actualpaymentamount"].mean(),
        # Brief-suggested names:
        "Ratio_currbalance_creditlimit": g["utilisation"].mean(),
        "utilisation_max": g["utilisation"].max(),
        # Single snapshot, so trend is proxied by balance vs high credit.
        "utilisation_trend": g["balance_to_high_credit"].mean(),
        "payment_history_mean_length": g["ph_months"].mean(),
        "payment_history_avg_dpd_0_29_bucket": g["ph_share_0_29"].mean(),
        "payment_history_share_30_plus": g["ph_share_30_plus"].mean(),
        "payment_history_mean_dpd": g["ph_mean_dpd"].mean(),
        "payment_history_max_dpd": g["ph_max_dpd"].max(),
        "min_months_last_30_plus": g["months_last_30_plus"].min(),
    })
    # Share of accounts that are not credit cards (proxy for
    # "unsecured others" - no secured/unsecured codebook was supplied).
    out["perc_unsecured_others"] = 1 - out["acct_card_count"] / out["acct_count"]
    out["log1p_total_cur_balance"] = np.log1p(out["total_cur_balance"].clip(lower=0))
    out["log1p_total_high_credit"] = np.log1p(out["total_high_credit"].clip(lower=0))
    return out.reset_index()


# --------------------------------------------------------------------------
# Enquiry features
# --------------------------------------------------------------------------
def build_enquiry_features(enq: pd.DataFrame,
                           observation_dates: pd.Series) -> pd.DataFrame:
    """Aggregate Cust_Enquiry to one row per customer.

    Recency is measured against each customer's observation date
    (dt_opened in demographics).
    """
    df = enq.drop_duplicates().copy()
    df["obs_dt"] = df["customer_no"].map(observation_dates)
    df["days_before_obs"] = (df["obs_dt"] - df["enquiry_dt"]).dt.days
    df = df[df["days_before_obs"] >= 0]  # drop any post-observation leakage

    g = df.groupby("customer_no")
    out = pd.DataFrame({
        "enquiry_count": g.size(),
        "count_enquiry_recency_90": df.assign(
            f=(df["days_before_obs"] <= 90).astype(int)
        ).groupby("customer_no")["f"].sum(),
        "count_enquiry_recency_365": df.assign(
            f=(df["days_before_obs"] <= 365).astype(int)
        ).groupby("customer_no")["f"].sum(),
        "days_since_last_enquiry": g["days_before_obs"].min(),
        "mean_diff_open_enquiry_dt": g["days_before_obs"].mean(),
        "enquiry_amt_mean": g["enq_amt"].mean(),
        "enquiry_amt_max": g["enq_amt"].max(),
        "enquiry_purpose_nunique": g["enq_purpose"].nunique(),
        # Most frequent single enquiry purpose count for the customer.
        "max_freq_enquiry": df.groupby(
            ["customer_no", "enq_purpose"]).size().groupby(level=0).max(),
    })
    out["log1p_enquiry_amt_mean"] = np.log1p(out["enquiry_amt_mean"].clip(lower=0))
    out["log1p_enquiry_amt_max"] = np.log1p(out["enquiry_amt_max"].clip(lower=0))
    return out.reset_index()


# --------------------------------------------------------------------------
# Full feature matrix
# --------------------------------------------------------------------------
def build_feature_matrix(acc: pd.DataFrame, enq: pd.DataFrame,
                         dem: pd.DataFrame) -> pd.DataFrame:
    """Merge all blocks; customers without bureau history get 0 + flags."""
    demo = build_demographic_features(dem)
    obs = dem.set_index("customer_no")["dt_opened"]
    acct = build_account_features(acc)
    enqf = build_enquiry_features(enq, obs)

    X = demo.merge(acct, on="customer_no", how="left")
    X = X.merge(enqf, on="customer_no", how="left")
    X["has_account_history"] = X["acct_count"].notna().astype(int)
    X["has_enquiry_history"] = X["enquiry_count"].notna().astype(int)

    bureau_cols = [c for c in list(acct.columns) + list(enqf.columns)
                   if c != "customer_no"]
    X[bureau_cols] = X[bureau_cols].fillna(0)

    X["Bad_label"] = dem.set_index("customer_no").loc[
        X["customer_no"], "Bad_label"].values
    return X
