# Bank GoodCredit — Credit Risk Prediction

**Author:** Dileep Atluri
**Client brief:** DataMites PR-0015 · Banking — Risk

Predict the credit-risk score of current credit-card customers:
`Bad_label = 1` means Bad credit history (30+ days past due bucket),
`0` means Good. The brief's benchmark is an ensemble with **Gini 37.9**
(66 features; decile bad rates 11.71% worst → 1.32% best).

## Results (this sample — read the limitation below)

| Model | OOF AUC | OOF Gini | OOF KS | Hold-out Gini |
|---|---|---|---|---|
| Logistic Regression | 0.595 | 19.0 | 0.242 | 56.3 |
| **Random Forest (selected)** | **0.691** | **38.1** | **0.376** | 28.5 |
| Hist Gradient Boosting | 0.658 | 31.6 | 0.288 | 40.8 |

Random Forest out-of-fold Gini **38.1** is marginally above the 37.9 benchmark,
but hold-out Gini is 28.5 and other models swing widely — with only **33 bads**
the honest conclusion is performance *around* the benchmark with wide
uncertainty. Worst-decile bad rate 12.0% vs best-decile 2.0% (OOF); worst 10%
of customers capture 36.4% of all bads. Full detail: `reports/model_evaluation.md`.

## ⚠️ Data limitation

The supplied CSVs are small samples (~1,000 rows each) that barely overlap:
of 1,000 labelled customers, only **8** have account history and **51** have
enquiry history (**941 have neither**; bad rate 3.30%). Bureau/payment-history
features are built exactly as briefed but are zero/flagged for ~94% of
customers in this sample, so the model rests mainly on application/demographic
features. The pipeline is designed to run unchanged on the full bureau extract.

## Data

| File | Rows | Content |
|---|---|---|
| `data/raw/Cust_Demographics.csv` | 1,000 | Application features `feature_1..79` (obscured) + `Bad_label` |
| `data/raw/Cust_Account.csv` | 1,000 | Historical accounts + payment-history DPD strings |
| `data/raw/Cust_Enquiry.csv` | 1,000 | Credit enquiries (date, purpose, amount) |

## Approach

1. **EDA** (`notebooks/01_eda.ipynb`) — overlap, missingness, duplicates,
   PII/constant-column decisions, payment-history code parsing.
2. **Feature engineering** (`src/feature_engineering.py`) — customer-level
   aggregation: DPD buckets (`payment_history_avg_dpd_0_29_bucket`,
   `min_months_last_30_plus`), utilisation (`Ratio_currbalance_creditlimit`,
   `utilisation_trend` proxy), enquiry recency 90/365, `max_freq_enquiry`,
   cleaned demographics (age/tenure derived, PII dropped, one-hot categoricals).
   Final matrix: **1,000 × 157 features** (`data/processed/feature_matrix.csv`).
3. **Modelling** (`src/train.py`) — Logistic Regression vs Random Forest vs
   Hist Gradient Boosting; balanced class weights for the 3.3% bad rate;
   selection by 5-fold stratified CV out-of-fold Gini + 80/20 hold-out check;
   `random_state=42` everywhere.
4. **Evaluation** (`src/evaluate.py`) — AUC, Gini = 2·AUC−1, KS, decile rank
   ordering, feature gain (`reports/`).
5. **Scoring app** (`app/streamlit_app.py`) — manual form (top features) and
   batch CSV upload; outputs P(Bad), Good/Bad class and Low/Medium/High band.

## How to run

```bash
pip install -r requirements.txt
python src/train.py                 # rebuild features, train, save model + reports
streamlit run app/streamlit_app.py  # scoring app
jupyter notebook notebooks/         # EDA -> feature engineering -> modelling
```

## Folder structure

```
bank-goodcredit-credit-risk/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                  # Cust_Account.csv, Cust_Enquiry.csv, Cust_Demographics.csv
│   └── processed/            # feature_matrix.csv (1,000 x 157 + target)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling_evaluation.ipynb
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
├── models/
│   ├── credit_risk_model.pkl
│   └── feature_columns.json  # feature list, training medians, risk-band thresholds
├── reports/
│   ├── model_evaluation.md
│   ├── decile_rank_ordering.csv
│   ├── feature_gain.csv
│   └── metrics.json
└── app/
    └── streamlit_app.py
```

## Tech stack

Python 3.12 · pandas · NumPy · scikit-learn · Streamlit
"# bank-goodcredit-credit-risk" 
"# bank-goodcredit-credit-risk" 
"# bank-goodcredit-credit-risk" 
