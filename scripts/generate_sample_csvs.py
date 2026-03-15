"""
Generate sample CSV files for real-data testing.
Uses the same data generators as training so columns match exactly.
Run from project root: python scripts/generate_sample_csvs.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.train_models import (
    _generate_churn_data,
    _generate_credit_data,
    _generate_fraud_data,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def main():
    # Reference-style CSVs (base features + target) for load_real_reference_data.py
    churn = _generate_churn_data(200, seed=123)
    churn[["age", "tenure", "balance", "num_products", "has_credit_card", "is_active_member", "churn"]].to_csv(
        DATA_DIR / "churn_reference.csv", index=False
    )
    print("Wrote data/churn_reference.csv")

    credit = _generate_credit_data(200, seed=123)
    credit[["income", "age", "debt_ratio", "num_credit_lines", "num_dependents", "credit_risk"]].to_csv(
        DATA_DIR / "credit_risk_reference.csv", index=False
    )
    print("Wrote data/credit_risk_reference.csv")

    fraud = _generate_fraud_data(200, seed=123)
    fraud[["amount", "time_of_day", "num_transactions_today", "distance_from_home", "fraud"]].to_csv(
        DATA_DIR / "fraud_reference.csv", index=False
    )
    print("Wrote data/fraud_reference.csv")

    # Request-style CSVs (no target) for send_real_predictions.py – same columns as API
    churn[["age", "tenure", "balance", "num_products", "has_credit_card", "is_active_member"]].head(100).to_csv(
        DATA_DIR / "churn_requests.csv", index=False
    )
    credit[["income", "age", "debt_ratio", "num_credit_lines", "num_dependents"]].head(100).to_csv(
        DATA_DIR / "credit_risk_requests.csv", index=False
    )
    fraud[["amount", "time_of_day", "num_transactions_today", "distance_from_home"]].head(100).to_csv(
        DATA_DIR / "fraud_requests.csv", index=False
    )
    print("Wrote data/churn_requests.csv, data/credit_risk_requests.csv, data/fraud_requests.csv")
    print("Reference CSVs have a target column (churn/credit_risk/fraud); request CSVs are for send_real_predictions.py.")


if __name__ == "__main__":
    main()
