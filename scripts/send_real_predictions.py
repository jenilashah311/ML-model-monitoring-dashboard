"""
Send prediction requests to the API from a CSV file (real or sample data).

Each row becomes one POST to the corresponding predict endpoint. Use this to
fill the predictions table with real traffic so the monitoring dashboard shows
accuracy and drift from your data.

Usage:
  export API_URL=http://localhost:8000   # optional
  python scripts/send_real_predictions.py --model churn --csv data/churn_requests.csv
  python scripts/send_real_predictions.py --model credit_risk --csv credit.csv --delay 0.1
  python scripts/send_real_predictions.py --model fraud --csv fraud.csv --limit 200
"""

import argparse
import os
import sys
import time

import pandas as pd
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

# Required columns per model (must match API request body)
MODEL_ENDPOINTS = {
    "churn": {
        "path": "/predict/churn",
        "columns": ["age", "tenure", "balance", "num_products", "has_credit_card", "is_active_member"],
    },
    "credit_risk": {
        "path": "/predict/credit",
        "columns": ["income", "age", "debt_ratio", "num_credit_lines", "num_dependents"],
    },
    "fraud": {
        "path": "/predict/fraud",
        "columns": ["amount", "time_of_day", "num_transactions_today", "distance_from_home"],
    },
}


def send_predictions(model_name: str, csv_path: str, delay: float = 0.05, limit: int | None = None) -> tuple[int, int]:
    if model_name not in MODEL_ENDPOINTS:
        raise ValueError(f"Unknown model: {model_name}. Use one of {list(MODEL_ENDPOINTS)}")
    cfg = MODEL_ENDPOINTS[model_name]
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    missing = set(cfg["columns"]) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}. Required: {cfg['columns']}")
    rows = df[cfg["columns"]].head(limit) if limit else df[cfg["columns"]]
    ok, err = 0, 0
    url = f"{API_URL.rstrip('/')}{cfg['path']}"
    for i, row in rows.iterrows():
        payload = row.astype(float).fillna(0).astype(int).to_dict() if row.dtype == object else row.to_dict()
        payload = {k: _num(payload[k]) for k in payload}
        try:
            r = requests.post(url, json=payload, timeout=10)
            r.raise_for_status()
            ok += 1
        except Exception as e:
            err += 1
            if err <= 3:
                print(f"  Row {i} error: {e}")
        time.sleep(delay)
    return ok, err


def _num(x):
    if pd.isna(x):
        return 0
    if isinstance(x, (int, float)):
        return int(x) if isinstance(x, float) and x == int(x) else x
    s = str(x).strip()
    if "." in s:
        return float(s)
    return int(float(s))


def main():
    parser = argparse.ArgumentParser(description="Send prediction requests from CSV to the API")
    parser.add_argument("--model", choices=list(MODEL_ENDPOINTS), required=True)
    parser.add_argument("--csv", required=True, help="Path to CSV with feature columns")
    parser.add_argument("--delay", type=float, default=0.05, help="Seconds between requests")
    parser.add_argument("--limit", type=int, default=None, help="Max number of rows to send")
    args = parser.parse_args()
    if not os.path.isfile(args.csv):
        print(f"File not found: {args.csv}")
        sys.exit(1)
    print(f"API: {API_URL}, model: {args.model}, CSV: {args.csv}")
    try:
        r = requests.get(f"{API_URL.rstrip('/')}/health", timeout=5)
        r.raise_for_status()
    except Exception as e:
        print("API not reachable:", e)
        sys.exit(1)
    ok, err = send_predictions(args.model, args.csv, delay=args.delay, limit=args.limit)
    print(f"Done: {ok} OK, {err} errors. Predictions are stored; check Grafana after the next monitoring run.")


if __name__ == "__main__":
    main()
