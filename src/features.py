"""Shared data loading and preprocessing for the bank term deposit project.

Used by the notebook (training) and by predict.py (demo), so both apply
exactly the same steps.
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-additional-full.csv"

CATEGORICAL = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUMERIC = [
    "age", "campaign", "previous", "prev_contacted", "pdays_clean",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed",
]
# Only known after the call ends, so it cannot be used for a pre-call model.
LEAKY = ["duration"]


def load_raw(path=DATA_PATH):
    """Read the UCI CSV (semicolon separated) and drop exact duplicate rows."""
    df = pd.read_csv(path, sep=";")
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def add_features(df):
    """pdays = 999 means the client was never contacted before.

    Left as-is, 999 looks like a huge number of days to linear models.
    We split it into a yes/no flag and a cleaned day count (0 when never contacted).
    """
    df = df.copy()
    df["prev_contacted"] = (df["pdays"] != 999).astype(int)
    df["pdays_clean"] = df["pdays"].where(df["pdays"] != 999, 0)
    return df


def split_xy(df, include_duration=False):
    df = add_features(df)
    cols = CATEGORICAL + NUMERIC + (LEAKY if include_duration else [])
    X = df[cols]
    y = (df["y"] == "yes").astype(int) if "y" in df else None
    return X, y


def make_preprocessor(include_duration=False, scale=True):
    """One-hot encode categoricals ("unknown" kept as its own level) and scale numerics."""
    num = NUMERIC + (LEAKY if include_duration else [])
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", num_step, num),
    ])
