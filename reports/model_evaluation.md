# Model Evaluation — Bank GoodCredit Credit Risk (PR-0015)

**Author:** Dileep Atluri
**Target:** `Bad_label` (1 = Bad credit history, 30 DPD+; 0 = Good)
**Benchmark (brief):** ensemble, 66 features, **Gini 37.9**, decile bad rates 11.71% (worst) → 1.32% (best)

## 1. Data exploration — findings and decisions

| Table | Rows | Customers | Notes |
|---|---|---|---|
| Cust_Demographics | 1,000 | 1,000 | `feature_1..79` obscured + `Bad_label`; **33 bads, bad rate 3.30%** |
| Cust_Account | 1,000 | 123 | 5 duplicate rows; accounts/customer median 5, max 54 |
| Cust_Enquiry | 1,000 | 51 | 40 duplicate rows; enquiries/customer median 11, max 117 |

**Key limitation (stated plainly):** the supplied CSVs are small samples that barely
overlap. Of the 1,000 labelled customers, only **8 (0.8%)** have account history,
**51 (5.1%)** have enquiry history, **0** have both and **941 (94.1%)** have neither.
Bureau features are therefore zero/flagged for ~94% of customers and cannot drive
this sample's model. They are still built exactly as briefed so the pipeline runs
unchanged on the full bureau extract, where they should matter far more.

Findings → decisions:

- **Imbalance:** 3.3% bads → balanced class weights (sample weights for gradient
  boosting); model selection by 5-fold stratified cross-validation out-of-fold (OOF)
  Gini, with an 80/20 stratified hold-out reported alongside (hold-out has only
  7 bads, so it is too noisy to rank models alone).
- **Missingness:** `amt_past_due` 99.5% missing; `creditlimit` 76.3% missing (only
  card-type accounts carry one); `closed_dt` 55.5% missing = account open (used as
  flag). Demographics: 11 features >50% missing, `feature_10` 100% missing → dropped.
- **Duplicates:** exact duplicate columns `feature_59==11`, `68==34`, `69==35` → one
  copy dropped. Product codes `feature_12/13` duplicate card type `feature_1` → dropped.
- **PII / ID-like:** masked PAN-like (`feature_20/47`), phone-like (`22/77`), full DOB
  (`21/75`; age derived from birth-year `feature_63`), free-text designation (`38`),
  internal codes (`15/16`), office-email domain (`45`), pincode-like (`29/44/66`) → dropped.
- **Constant / sparse:** `feature_5/6/54/62` constant; `8/9/17/18/49/57/61/73/74`
  >90% missing → dropped.
- **Sentinels:** `feature_3` looks like a bureau score (553–881) with `-1` sentinel →
  missing + flag. `feature_39` year with `0` sentinel → years-since + NaN.
- **Card type signal:** Golf Card bad rate **23.3%** (7/30) vs Titanium 2.4%.
- **Univariate signal:** income/salary/limit-like `feature_7/35/52` strongest
  (AUC ≈ 0.33, higher → safer) → log1p-transformed.
- **Account types:** no codebook supplied. `acct_type=10` is the only type with a
  credit limit (44% have one; all others 0%) → treated as credit-card type.
  `perc_unsecured_others` proxied as share of non-card accounts (assumption documented).
- **Payment history:** 3-char codes, most-recent month first; `000`–`900` = DPD,
  `STD` = on-time (0), `XXX` = no info (excluded), alpha codes = special status.
- **Leakage guard:** enquiries after the observation date (`dt_opened`) are dropped
  in feature engineering (none occurred in this sample). One customer whose single
  enquiry row has a missing enquiry date is left with no usable enquiry features,
  so 50 customers carry enquiry features in the matrix.

## 2. Feature matrix

**1,000 customers × 157 features** (`data/processed/feature_matrix.csv`), in three blocks:

- **Demographics/application** (cleaned): derived age, entry-to-open days, existing-
  relationship months, bureau-score-like field + missing flags, numeric pass-throughs,
  log1p money fields, one-hot categoricals (rare levels <10 grouped as Other,
  missing as its own level).
- **Account/payment-history** (brief-suggested names kept): `payment_history_avg_dpd_0_29_bucket`,
  `min_months_last_30_plus`, `Ratio_currbalance_creditlimit`, `utilisation_trend`
  (single snapshot → proxied by balance/high-credit), `total/mean_diff_lastpaymt_opened_dt`,
  `payment_history_mean_length`, `perc_unsecured_others`, plus counts, balances,
  account age, days since last payment, DPD share/mean/max.
- **Enquiry**: `count_enquiry_recency_90`, `count_enquiry_recency_365`,
  `max_freq_enquiry`, `mean_diff_open_enquiry_dt`, counts, recency, amount stats.
- Presence flags `has_account_history` / `has_enquiry_history`; bureau features
  zero-filled where history is absent; remaining NaNs median-imputed in the pipeline.

### Feature gain (top 20, Random Forest impurity importance; full list in `feature_gain.csv`)

| feature | gain |
| --- | --- |
| log1p_feature_7 | 0.0936 |
| log1p_feature_35 | 0.0646 |
| days_entry_to_open | 0.0629 |
| days_feature2_to_open | 0.0568 |
| feature_30 | 0.0557 |
| log1p_feature_52 | 0.049 |
| existing_relationship_months | 0.0377 |
| bureau_score_like_feature_3 | 0.0371 |
| age_at_open | 0.0305 |
| feature_40 | 0.0267 |
| years_since_feature_39 | 0.0215 |
| feature_1_Titanium Deligh | 0.0215 |
| feature_65 | 0.0202 |
| feature_41 | 0.0199 |
| feature_1_Golf Card | 0.0184 |
| feature_36_Private Ltd. Co. | 0.0176 |
| feature_32_Rente | 0.016 |
| feature_64 | 0.0159 |
| feature_56 | 0.0145 |
| feature_50_N | 0.0143 |

Top gain is dominated by income/salary/limit-like fields and application-timing
fields. Bureau features contribute ~nothing **in this sample** because 94% of
customers have no bureau history in the extract — not because they lack signal.

## 3. Model evaluation

Gini = 2·AUC − 1 (reported as % to compare with benchmark 37.9). KS = max TPR−FPR separation.

| Model | OOF AUC | OOF Gini | OOF KS | Hold-out AUC | Hold-out Gini | Hold-out KS |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.595 | 19.0 | 0.242 | 0.782 | 56.3 | 0.570 |
| **Random Forest (selected)** | **0.691** | **38.1** | **0.376** | 0.642 | 28.5 | 0.315 |
| Hist Gradient Boosting | 0.658 | 31.6 | 0.288 | 0.704 | 40.8 | 0.419 |

**Comparison vs benchmark 37.9 — honest read:** Random Forest's out-of-fold Gini
(38.1) is marginally above the benchmark, but its hold-out Gini is 28.5, and
Logistic Regression swings from 19.0 (OOF) to 56.3 (hold-out). With only 33 bads
these swings are expected. The correct conclusion is performance **around** the
benchmark with very wide uncertainty — not a proven beat. The benchmark was also
built on the full data with real bureau history for every customer, which this
sample lacks.

Hold-out confusion matrix (Random Forest, 0.5 threshold, 200 customers, 7 bads):
TN 179, FP 14, FN 5, TP 2 (bad recall 0.29, precision 0.13). At a 3.3% base rate
the 0.5 threshold is not the operating point a bank would use; the score's value
is rank ordering (deciles below), with cut-offs set by policy.

### Decile rank ordering (Random Forest, out-of-fold scores, worst decile first)

| decile | customers | bad_count | bad rate % | cumulative bad capture % |
| --- | --- | --- | --- | --- |
| 1.0 | 100.0 | 12.0 | 12.0 | 36.36 |
| 2.0 | 100.0 | 6.0 | 6.0 | 54.55 |
| 3.0 | 100.0 | 2.0 | 2.0 | 60.61 |
| 4.0 | 100.0 | 1.0 | 1.0 | 63.64 |
| 5.0 | 100.0 | 5.0 | 5.0 | 78.79 |
| 6.0 | 100.0 | 0.0 | 0.0 | 78.79 |
| 7.0 | 100.0 | 1.0 | 1.0 | 81.82 |
| 8.0 | 100.0 | 1.0 | 1.0 | 84.85 |
| 9.0 | 100.0 | 3.0 | 3.0 | 93.94 |
| 10.0 | 100.0 | 2.0 | 2.0 | 100.0 |

Worst decile bad rate **12.0%** vs best decile **2.0%**; the worst 10% of customers
capture **36.4%** of all bads, worst 20% capture 54.5%. Ordering is not perfectly
monotonic (decile 5: 5.0%, decile 9: 3.0%) — small-sample noise (100 customers and
~3 bads per decile on average). Benchmark deciles ran 11.71% → 1.32% on far more data.

## 4. Limitations & next steps

1. **Sample size / overlap** is the binding constraint: 1,000 customers, 33 bads,
   94% without bureau history. Re-run on the full extract before any policy use.
2. Scores are **not calibrated** to the 3.3% population bad rate (balanced class
   weights); risk bands in the app use OOF score deciles. Calibrate (Platt/isotonic)
   on full data if probability estimates are needed.
3. No codebook for `acct_type` / `enq_purpose` / obscured features — interpretations
   above are data-driven assumptions, flagged where made.
4. Next steps on full data: bureau-feature-led model, monotonicity checks,
   stability (PSI) and fairness review, champion/challenger vs the 37.9 benchmark.
