"""
Train three scikit-learn models for the ML Monitoring Dashboard:
1. Credit Risk Prediction (binary classification)
2. Customer Churn Prediction (binary classification)
3. Fraud Detection (binary classification)

Includes data preprocessing, feature engineering, training, and saving with joblib.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Output directory for saved models and encoders
SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"
SAVED_MODELS_DIR.mkdir(exist_ok=True)


# ---------- 1. Credit Risk Prediction ----------
def _generate_credit_data(n_samples: int = 2000, seed: int = 42):
    """Generate synthetic credit risk dataset."""
    np.random.seed(seed)
    n = n_samples
    income = np.random.lognormal(10, 0.5, n).astype(float)
    age = np.random.randint(22, 70, n)
    debt_ratio = np.random.beta(2, 5, n)
    num_credit_lines = np.random.poisson(5, n)
    num_dependents = np.random.poisson(1, n)
    # Target: high risk if debt_ratio high and income low
    risk = (
        (debt_ratio > 0.4) & (income < np.median(income))
    ) | (num_credit_lines > 8)
    risk = risk.astype(int)
    df = pd.DataFrame({
        "income": income,
        "age": age,
        "debt_ratio": debt_ratio,
        "num_credit_lines": num_credit_lines,
        "num_dependents": num_dependents,
        "credit_risk": risk,
    })
    return df


def train_credit_risk_model():
    """Preprocess, engineer features, train and save Credit Risk model."""
    df = _generate_credit_data(2000)
    # Feature engineering
    df["income_per_dependent"] = df["income"] / (df["num_dependents"] + 1)
    df["debt_burden"] = df["debt_ratio"] * df["income"]
    feature_cols = ["income", "age", "debt_ratio", "num_credit_lines", "num_dependents", "income_per_dependent", "debt_burden"]
    X = df[feature_cols]
    y = df["credit_risk"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print("Credit Risk Model - Accuracy:", accuracy_score(y_test, y_pred))
    joblib.dump(model, SAVED_MODELS_DIR / "credit_risk_model.joblib")
    joblib.dump(scaler, SAVED_MODELS_DIR / "credit_risk_scaler.joblib")
    with open(SAVED_MODELS_DIR / "credit_risk_features.json", "w") as f:
        json.dump(feature_cols, f)
    return model, scaler, feature_cols


# ---------- 2. Customer Churn Prediction ----------
def _generate_churn_data(n_samples: int = 2000, seed: int = 42):
    """Generate synthetic churn dataset."""
    np.random.seed(seed)
    n = n_samples
    age = np.random.randint(18, 70, n)
    tenure = np.random.randint(0, 10, n)
    balance = np.random.exponential(10000, n).astype(float)
    num_products = np.random.randint(1, 5, n)
    has_credit_card = np.random.binomial(1, 0.6, n)
    is_active_member = np.random.binomial(1, 0.5, n)
    # Churn: higher if low tenure, low balance, inactive
    churn = (
        (tenure < 2) & (balance < 5000)
    ) | ((is_active_member == 0) & (num_products == 1))
    churn = churn.astype(int)
    return pd.DataFrame({
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "num_products": num_products,
        "has_credit_card": has_credit_card,
        "is_active_member": is_active_member,
        "churn": churn,
    })


def train_churn_model():
    """Preprocess, engineer features, train and save Churn model."""
    df = _generate_churn_data(2000)
    df["balance_per_product"] = df["balance"] / df["num_products"]
    df["engagement_score"] = df["is_active_member"] * 2 + df["has_credit_card"]
    feature_cols = ["age", "tenure", "balance", "num_products", "has_credit_card", "is_active_member", "balance_per_product", "engagement_score"]
    X = df[feature_cols]
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print("Churn Model - Accuracy:", accuracy_score(y_test, y_pred))
    joblib.dump(model, SAVED_MODELS_DIR / "churn_model.joblib")
    joblib.dump(scaler, SAVED_MODELS_DIR / "churn_scaler.joblib")
    with open(SAVED_MODELS_DIR / "churn_features.json", "w") as f:
        json.dump(feature_cols, f)
    return model, scaler, feature_cols


# ---------- 3. Fraud Detection ----------
def _generate_fraud_data(n_samples: int = 2000, seed: int = 42):
    """Generate synthetic fraud dataset (imbalanced)."""
    np.random.seed(seed)
    n = n_samples
    amount = np.random.exponential(100, n).astype(float)
    time_of_day = np.random.randint(0, 24, n)
    num_transactions_today = np.random.poisson(5, n)
    distance_from_home = np.random.exponential(10, n).astype(float)
    # Fraud: rare, associated with high amount, odd hour, high distance
    fraud = (
        (amount > np.percentile(amount, 95)) & (distance_from_home > 20)
    ) | (((time_of_day >= 2) & (time_of_day <= 4)) & (amount > 200))
    fraud = fraud.astype(int)
    # Ensure some fraud
    fraud[: max(1, n // 50)] = 1
    np.random.shuffle(fraud)
    return pd.DataFrame({
        "amount": amount,
        "time_of_day": time_of_day,
        "num_transactions_today": num_transactions_today,
        "distance_from_home": distance_from_home,
        "fraud": fraud,
    })


def train_fraud_model():
    """Preprocess, engineer features, train and save Fraud model."""
    df = _generate_fraud_data(2000)
    df["amount_per_transaction"] = df["amount"] / (df["num_transactions_today"] + 1)
    df["risk_hour"] = ((df["time_of_day"] >= 0) & (df["time_of_day"] <= 5)).astype(int)
    feature_cols = ["amount", "time_of_day", "num_transactions_today", "distance_from_home", "amount_per_transaction", "risk_hour"]
    X = df[feature_cols]
    y = df["fraud"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print("Fraud Model - Accuracy:", accuracy_score(y_test, y_pred))
    joblib.dump(model, SAVED_MODELS_DIR / "fraud_model.joblib")
    joblib.dump(scaler, SAVED_MODELS_DIR / "fraud_scaler.joblib")
    with open(SAVED_MODELS_DIR / "fraud_features.json", "w") as f:
        json.dump(feature_cols, f)
    return model, scaler, feature_cols


def train_all_models():
    """Train all three models and save to disk."""
    print("Training Credit Risk model...")
    train_credit_risk_model()
    print("Training Churn model...")
    train_churn_model()
    print("Training Fraud model...")
    train_fraud_model()
    print("All models saved to", SAVED_MODELS_DIR)


if __name__ == "__main__":
    train_all_models()
