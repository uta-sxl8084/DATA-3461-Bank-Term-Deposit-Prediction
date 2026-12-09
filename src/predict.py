"""Score a customer with the saved model.

Usage (from the repo root):
    python src/predict.py                      # scores two built-in example customers
    python src/predict.py --csv path/to/file   # scores every row of a CSV (same columns as the UCI file, ';' separated)

Run notebooks/bank_term_deposit.ipynb first so models/final_model.joblib exists.
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import ROOT, split_xy  # noqa: E402

EXAMPLES = [
    {"age": 35, "job": "admin.", "marital": "single", "education": "university.degree",
     "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
     "month": "oct", "day_of_week": "tue", "campaign": 1, "pdays": 6, "previous": 1,
     "poutcome": "success", "emp.var.rate": -3.4, "cons.price.idx": 92.431,
     "cons.conf.idx": -26.9, "euribor3m": 0.754, "nr.employed": 5017.5},
    {"age": 45, "job": "blue-collar", "marital": "married", "education": "basic.9y",
     "default": "unknown", "housing": "no", "loan": "no", "contact": "telephone",
     "month": "may", "day_of_week": "mon", "campaign": 3, "pdays": 999, "previous": 0,
     "poutcome": "nonexistent", "emp.var.rate": 1.1, "cons.price.idx": 93.994,
     "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191.0},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="CSV of customers to score")
    args = ap.parse_args()

    saved = joblib.load(ROOT / "models" / "final_model.joblib")
    df = pd.read_csv(args.csv, sep=";") if args.csv else pd.DataFrame(EXAMPLES)
    X, _ = split_xy(df)
    prob = saved["model"].predict_proba(X)[:, 1]
    out = df[["age", "job", "contact", "month", "poutcome"]].copy()
    out["P(subscribe)"] = prob.round(3)
    out["decision"] = ["CALL" if p >= saved["threshold"] else "skip" for p in prob]
    print(f"Model: {saved['model_name']}, threshold {saved['threshold']:.3f}\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
