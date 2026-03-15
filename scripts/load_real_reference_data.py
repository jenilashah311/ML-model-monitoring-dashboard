"""
Load reference (baseline) data from CSV files for drift comparison.

Use your own CSV with the required columns per model. Column names must match
exactly, or use --map to rename (e.g. Exited -> churn).

Usage:
  # Load one model from a CSV (target column = churn, credit_risk, or fraud)
  python scripts/load_real_reference_data.py --model churn --csv path/to/churn.csv

  # Load all three from a directory (files: churn.csv, credit_risk.csv, fraud.csv)
  python scripts/load_real_reference_data.py --dir data/reference

  # Optional: clear existing reference data for the model first
  python scripts/load_real_reference_data.py --model churn --csv churn.csv --clear

Required CSV columns per model:
  churn:       age, tenure, balance, num_products, has_credit_card, is_active_member, churn
  credit_risk: income, age, debt_ratio, num_credit_lines, num_dependents, credit_risk
  fraud:       amount, time_of_day, num_transactions_today, distance_from_home, fraud
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db import get_cursor, insert_reference_data


# Required input columns (before derived); target column name per model
MODEL_CONFIG = {
    "churn": {
        "features": ["age", "tenure", "balance", "num_products", "has_credit_card", "is_active_member"],
        "target_col": "churn",
        "derived": lambda row: {
            "balance_per_product": float(row["balance"]) / max(1, int(row["num_products"])),
            "engagement_score": int(row.get("is_active_member", 0)) * 2 + int(row.get("has_credit_card", 0)),
        },
    },
    "credit_risk": {
        "features": ["income", "age", "debt_ratio", "num_credit_lines", "num_dependents"],
        "target_col": "credit_risk",
        "derived": lambda row: {
            "income_per_dependent": float(row["income"]) / max(1, int(row.get("num_dependents", 0)) + 1),
            "debt_burden": float(row["debt_ratio"]) * float(row["income"]),
        },
    },
    "fraud": {
        "features": ["amount", "time_of_day", "num_transactions_today", "distance_from_home"],
        "target_col": "fraud",
        "derived": lambda row: {
            "amount_per_transaction": float(row["amount"]) / max(1, int(row.get("num_transactions_today", 0)) + 1),
            "risk_hour": 1 if 0 <= int(row.get("time_of_day", 12)) <= 5 else 0,
        },
    },
}


def _clear_reference(model_name: str) -> None:
    with get_cursor() as cur:
        cur.execute("DELETE FROM reference_data WHERE model_name = %s", (model_name,))


def load_reference_from_csv(model_name: str, csv_path: str, clear_first: bool = False) -> int:
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Unknown model: {model_name}. Use one of {list(MODEL_CONFIG)}")
    cfg = MODEL_CONFIG[model_name]
    df = pd.read_csv(csv_path)
    # Normalize column names (strip whitespace)
    df.columns = df.columns.str.strip()
    required = set(cfg["features"]) | {cfg["target_col"]}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}. Required: {required}")
    if clear_first:
        _clear_reference(model_name)
    count = 0
    for _, row in df.iterrows():
        row = row.to_dict()
        features = {k: _num(row[k]) for k in cfg["features"]}
        features.update(cfg["derived"](row))
        target_val = _num(row[cfg["target_col"]])
        if target_val not in (0, 1):
            target_val = 1 if float(target_val) > 0.5 else 0
        insert_reference_data(model_name, features, {"value": int(target_val)})
        count += 1
    return count


def _num(x):
    if pd.isna(x):
        return 0
    if isinstance(x, (int, float)):
        return x
    return float(x) if "." in str(x) else int(float(x))


def main():
    parser = argparse.ArgumentParser(description="Load reference data from CSV")
    parser.add_argument("--model", choices=list(MODEL_CONFIG), help="Model name (churn, credit_risk, fraud)")
    parser.add_argument("--csv", help="Path to CSV file")
    parser.add_argument("--dir", help="Directory containing churn.csv, credit_risk.csv, fraud.csv")
    parser.add_argument("--clear", action="store_true", help="Clear existing reference data for the model first")
    args = parser.parse_args()
    if args.dir:
        for name, fname in [("churn", "churn.csv"), ("credit_risk", "credit_risk.csv"), ("fraud", "fraud.csv")]:
            path = os.path.join(args.dir, fname)
            if os.path.isfile(path):
                n = load_reference_from_csv(name, path, clear_first=args.clear)
                print(f"  {name}: loaded {n} rows from {path}")
            else:
                print(f"  {name}: skip (no {path})")
        return
    if not args.model or not args.csv:
        parser.error("Provide --model and --csv, or --dir")
    if not os.path.isfile(args.csv):
        print(f"File not found: {args.csv}")
        sys.exit(1)
    n = load_reference_from_csv(args.model, args.csv, clear_first=args.clear)
    print(f"Loaded {n} reference rows for {args.model} from {args.csv}")


def _print_db_help():
    print()
    print("The script needs PostgreSQL with the ml_monitoring database.")
    print("  1. Start the stack:  docker compose -f docker/docker-compose.yml up -d")
    print("  2. Wait for init_db to finish, then use the DB on host port 5433:")
    print("     export DATABASE_URL=postgresql://postgres:postgres@localhost:5433/ml_monitoring")
    print("     python scripts/load_real_reference_data.py --model churn --csv data/churn_reference.csv --clear")
    print("  (Postgres is mapped to 5433 to avoid clashing with a local PostgreSQL on 5432.)")
    print("  Or run inside Docker: docker compose -f docker/docker-compose.yml run --rm -v \"$(pwd):/app\" -w /app api python scripts/load_real_reference_data.py --model churn --csv data/churn_reference.csv --clear")
    print()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        err_str = str(e).lower()
        if "does not exist" in err_str or "connection" in err_str or "connect" in err_str:
            print("Error:", e)
            _print_db_help()
            sys.exit(1)
        raise
