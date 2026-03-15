"""
Seed reference_data table with baseline rows for Evidently drift comparison.
Uses the same synthetic data generation as training (without labels).
Run after DB is up and before starting the monitoring worker.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db import insert_reference_data

# Import data generators from train_models
from models.train_models import (
    _generate_credit_data,
    _generate_churn_data,
    _generate_fraud_data,
)


def seed_churn(n: int = 500):
    df = _generate_churn_data(n, seed=42)
    df["balance_per_product"] = df["balance"] / df["num_products"]
    df["engagement_score"] = df["is_active_member"] * 2 + df["has_credit_card"]
    for _, row in df.iterrows():
        features = {
            "age": int(row["age"]),
            "tenure": int(row["tenure"]),
            "balance": float(row["balance"]),
            "num_products": int(row["num_products"]),
            "has_credit_card": int(row["has_credit_card"]),
            "is_active_member": int(row["is_active_member"]),
            "balance_per_product": float(row["balance_per_product"]),
            "engagement_score": int(row["engagement_score"]),
        }
        insert_reference_data("churn", features, {"value": int(row["churn"])})


def seed_credit(n: int = 500):
    df = _generate_credit_data(n, seed=42)
    df["income_per_dependent"] = df["income"] / (df["num_dependents"] + 1)
    df["debt_burden"] = df["debt_ratio"] * df["income"]
    for _, row in df.iterrows():
        features = {
            "income": float(row["income"]),
            "age": int(row["age"]),
            "debt_ratio": float(row["debt_ratio"]),
            "num_credit_lines": int(row["num_credit_lines"]),
            "num_dependents": int(row["num_dependents"]),
            "income_per_dependent": float(row["income_per_dependent"]),
            "debt_burden": float(row["debt_burden"]),
        }
        insert_reference_data("credit_risk", features, {"value": int(row["credit_risk"])})


def seed_fraud(n: int = 500):
    df = _generate_fraud_data(n, seed=42)
    df["amount_per_transaction"] = df["amount"] / (df["num_transactions_today"] + 1)
    df["risk_hour"] = ((df["time_of_day"] >= 0) & (df["time_of_day"] <= 5)).astype(int)
    for _, row in df.iterrows():
        features = {
            "amount": float(row["amount"]),
            "time_of_day": int(row["time_of_day"]),
            "num_transactions_today": int(row["num_transactions_today"]),
            "distance_from_home": float(row["distance_from_home"]),
            "amount_per_transaction": float(row["amount_per_transaction"]),
            "risk_hour": int(row["risk_hour"]),
        }
        insert_reference_data("fraud", features, {"value": int(row["fraud"])})


def main():
    print("Seeding reference data for churn, credit_risk, fraud...")
    seed_churn(500)
    seed_credit(500)
    seed_fraud(500)
    print("Done.")


if __name__ == "__main__":
    main()
