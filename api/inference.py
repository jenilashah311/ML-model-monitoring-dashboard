"""
Model loading and inference for the Prediction API.
Loads joblib models and scalers, runs preprocessing and prediction.
"""

import json
import joblib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Default path to saved models (override for Docker)
MODELS_BASE = Path(__file__).resolve().parent.parent / "models" / "saved_models"


def _load_model(name: str) -> Tuple[Any, Any, List[str]]:
    """Load model, scaler, and feature list by base name (e.g. churn, credit_risk, fraud)."""
    model = joblib.load(MODELS_BASE / f"{name}_model.joblib")
    scaler = joblib.load(MODELS_BASE / f"{name}_scaler.joblib")
    with open(MODELS_BASE / f"{name}_features.json") as f:
        features = json.load(f)
    return model, scaler, features


def _ensure_df(features: List[str], payload: Dict[str, Any]) -> "pd.DataFrame":
    import pandas as pd
    row = {}
    for col in features:
        if col not in payload:
            raise ValueError(f"Missing feature: {col}")
        row[col] = [payload[col]]
    return pd.DataFrame(row)


# Lazy-loaded model cache
_models_cache: Dict[str, Tuple[Any, Any, List[str]]] = {}


def get_model(name: str) -> Tuple[Any, Any, List[str]]:
    """Get or load model by name (churn, credit_risk, fraud)."""
    if name not in _models_cache:
        _models_cache[name] = _load_model(name)
    return _models_cache[name]


def predict_churn(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run churn model inference.
    Expected payload: age, tenure, balance, num_products, has_credit_card, is_active_member.
    Derived: balance_per_product, engagement_score computed here.
    """
    model, scaler, features = get_model("churn")
    balance = float(payload.get("balance", 0))
    num_products = int(payload.get("num_products", 1))
    payload = dict(payload)
    payload["balance_per_product"] = balance / max(1, num_products)
    payload["engagement_score"] = int(payload.get("is_active_member", 0)) * 2 + int(payload.get("has_credit_card", 0))
    df = _ensure_df(features, payload)
    X = scaler.transform(df)
    pred = int(model.predict(X)[0])
    return {"prediction": pred, "model": "churn"}


def predict_credit(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run credit risk model inference.
    Expected: income, age, debt_ratio, num_credit_lines, num_dependents.
    Derived: income_per_dependent, debt_burden.
    """
    model, scaler, features = get_model("credit_risk")
    income = float(payload.get("income", 0))
    num_dependents = int(payload.get("num_dependents", 0))
    debt_ratio = float(payload.get("debt_ratio", 0))
    payload = dict(payload)
    payload["income_per_dependent"] = income / max(1, num_dependents + 1)
    payload["debt_burden"] = debt_ratio * income
    df = _ensure_df(features, payload)
    X = scaler.transform(df)
    pred = int(model.predict(X)[0])
    return {"prediction": pred, "model": "credit_risk"}


def predict_fraud(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run fraud detection model inference.
    Expected: amount, time_of_day, num_transactions_today, distance_from_home.
    Derived: amount_per_transaction, risk_hour.
    """
    model, scaler, features = get_model("fraud")
    payload = dict(payload)
    amount = float(payload.get("amount", 0))
    num_tx = int(payload.get("num_transactions_today", 0))
    payload["amount_per_transaction"] = amount / max(1, num_tx + 1)
    payload["risk_hour"] = 1 if 0 <= int(payload.get("time_of_day", 12)) <= 5 else 0
    df = _ensure_df(features, payload)
    X = scaler.transform(df)
    pred = int(model.predict(X)[0])
    return {"prediction": pred, "model": "fraud"}
