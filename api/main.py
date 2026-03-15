"""
FastAPI Prediction API for ML Model Monitoring Dashboard.
Exposes POST /predict/churn, /predict/credit, /predict/fraud and stores predictions in PostgreSQL.
"""

import os
import sys
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.inference import predict_churn, predict_credit, predict_fraud
from database.db import insert_predictions

app = FastAPI(
    title="ML Model Monitoring Dashboard API",
    description="Prediction endpoints for Churn, Credit Risk, and Fraud models",
    version="1.0.0",
)


# ---------- Request schemas (minimal required fields; API accepts JSON with extras) ----------
class ChurnRequest(BaseModel):
    age: int = Field(..., ge=18, le=100)
    tenure: int = Field(..., ge=0, le=20)
    balance: float = Field(..., ge=0)
    num_products: int = Field(1, ge=1, le=10)
    has_credit_card: int = Field(0, ge=0, le=1)
    is_active_member: int = Field(0, ge=0, le=1)


class CreditRequest(BaseModel):
    income: float = Field(..., gt=0)
    age: int = Field(..., ge=18, le=100)
    debt_ratio: float = Field(..., ge=0, le=1)
    num_credit_lines: int = Field(0, ge=0, le=30)
    num_dependents: int = Field(0, ge=0, le=20)


class FraudRequest(BaseModel):
    amount: float = Field(..., ge=0)
    time_of_day: int = Field(0, ge=0, le=23)
    num_transactions_today: int = Field(0, ge=0, le=100)
    distance_from_home: float = Field(0.0, ge=0)


@app.get("/")
def root():
    """Root: link to docs and health."""
    return {
        "message": "ML Model Monitoring Dashboard API",
        "docs": "/docs",
        "health": "/health",
        "predict": ["POST /predict/churn", "POST /predict/credit", "POST /predict/fraud"],
    }


@app.get("/health")
def health():
    """Health check for load balancers and Docker."""
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/predict/churn")
def predict_churn_endpoint(body: ChurnRequest):
    """Run customer churn prediction and store result in PostgreSQL."""
    try:
        payload = body.model_dump()
        result = predict_churn(payload)
        pred = result["prediction"]
        insert_predictions("churn", payload, {"value": pred})
        return {"prediction": pred, "model": "churn", "timestamp": datetime.utcnow().isoformat()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/credit")
def predict_credit_endpoint(body: CreditRequest):
    """Run credit risk prediction and store result in PostgreSQL."""
    try:
        payload = body.model_dump()
        result = predict_credit(payload)
        pred = result["prediction"]
        insert_predictions("credit_risk", payload, {"value": pred})
        return {"prediction": pred, "model": "credit_risk", "timestamp": datetime.utcnow().isoformat()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/fraud")
def predict_fraud_endpoint(body: FraudRequest):
    """Run fraud detection prediction and store result in PostgreSQL."""
    try:
        payload = body.model_dump()
        result = predict_fraud(payload)
        pred = result["prediction"]
        insert_predictions("fraud", payload, {"value": pred})
        return {"prediction": pred, "model": "fraud", "timestamp": datetime.utcnow().isoformat()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
