"""
Simulate drifted data to demonstrate monitoring alerts.
Sends requests to the Prediction API with intentionally drifted inputs
(e.g. different distributions) so that Evidently detects drift and triggers alerts.

Usage:
  export API_URL=http://localhost:8000  # optional
  python simulate_drift.py
"""

import os
import random
import requests
import time
from typing import Any, Dict, List

API_URL = os.getenv("API_URL", "http://localhost:8000")


def _post(endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    r = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=10)
    r.raise_for_status()
    return r.json()


def simulate_churn_drift(n: int = 50):
    """
    Drift: much higher balance, lower tenure (different from reference).
    """
    for _ in range(n):
        payload = {
            "age": random.randint(25, 55),
            "tenure": random.randint(0, 2),  # low tenure
            "balance": random.uniform(50000, 200000),  # high balance (drift)
            "num_products": random.randint(1, 4),
            "has_credit_card": random.choice([0, 1]),
            "is_active_member": random.choice([0, 1]),
        }
        _post("/predict/churn", payload)
        time.sleep(0.05)


def simulate_credit_drift(n: int = 50):
    """
    Drift: very high debt_ratio, more credit lines.
    """
    for _ in range(n):
        payload = {
            "income": random.uniform(2000, 5000),
            "age": random.randint(30, 60),
            "debt_ratio": random.uniform(0.5, 0.95),  # high debt (drift)
            "num_credit_lines": random.randint(10, 25),  # more lines (drift)
            "num_dependents": random.randint(0, 5),
        }
        _post("/predict/credit", payload)
        time.sleep(0.05)


def simulate_fraud_drift(n: int = 50):
    """
    Drift: night hours, high amount, high distance.
    """
    for _ in range(n):
        payload = {
            "amount": random.uniform(500, 5000),  # high amount
            "time_of_day": random.choice([1, 2, 3, 4, 5]),  # night
            "num_transactions_today": random.randint(1, 20),
            "distance_from_home": random.uniform(50, 200),  # high distance (drift)
        }
        _post("/predict/fraud", payload)
        time.sleep(0.05)


def main():
    print("Checking API at", API_URL)
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
    except Exception as e:
        print("API not reachable:", e)
        print("Start the API with: uvicorn api.main:app --host 0.0.0.0 --port 8000")
        return

    print("Sending drifted traffic to trigger monitoring alerts...")
    simulate_churn_drift(60)
    print("  churn: 60 requests")
    simulate_credit_drift(60)
    print("  credit: 60 requests")
    simulate_fraud_drift(60)
    print("  fraud: 60 requests")
    print("Done. Wait ~5 minutes for the monitoring job to run, then check Grafana and alerts table.")


if __name__ == "__main__":
    main()
