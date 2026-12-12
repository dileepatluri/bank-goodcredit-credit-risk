"""Data loading utilities for the Bank GoodCredit credit-risk project.

Only the three CSV extracts supplied with the brief are used:
Cust_Account.csv, Cust_Enquiry.csv and Cust_Demographics.csv.
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATE_FMT = "%d-%b-%y"  # e.g. 18-Apr-15


def _parse_dates(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], format=DATE_FMT, errors="coerce")
    return df


def load_account(path: Path | None = None) -> pd.DataFrame:
    """Customer historical accounts + payment history (one row per account)."""
    df = pd.read_csv(path or RAW_DIR / "Cust_Account.csv", low_memory=False)
    return _parse_dates(
        df,
        ["dt_opened", "upload_dt", "opened_dt", "last_paymt_dt", "closed_dt",
         "reporting_dt", "paymt_str_dt", "paymt_end_dt"],
    )


def load_enquiry(path: Path | None = None) -> pd.DataFrame:
    """Credit enquiries (one row per enquiry)."""
    df = pd.read_csv(path or RAW_DIR / "Cust_Enquiry.csv", low_memory=False)
    return _parse_dates(df, ["dt_opened", "upload_dt", "enquiry_dt"])


def load_demographics(path: Path | None = None) -> pd.DataFrame:
    """Customer demographics / application features + Bad_label target.

    One row per customer. feature_1..feature_79 are obscured application
    fields from the source system.
    """
    df = pd.read_csv(path or RAW_DIR / "Cust_Demographics.csv", low_memory=False)
    return _parse_dates(df, ["dt_opened", "entry_time"])


def load_all():
    """Return (account, enquiry, demographics) DataFrames."""
    return load_account(), load_enquiry(), load_demographics()
