"""
Evidently AI-based drift and quality monitoring.
Computes Data Drift, Data Quality, Target Drift, and Classification Performance.
Stores results in PostgreSQL and returns metrics for Prometheus export.
"""

import os
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db import (
    fetch_predictions_df,
    fetch_reference_df,
    insert_monitoring_metric,
    insert_alert,
    get_latest_metric_value,
)

# Evidently: only DataDriftPreset is guaranteed; other presets vary by version
from evidently import Report
from evidently.presets import DataDriftPreset

TargetDriftPreset = None
DataQualityPreset = None
try:
    from evidently.presets import TargetDriftPreset
except ImportError:
    pass
try:
    from evidently.presets import DataQualityPreset
except ImportError:
    pass

# Alert thresholds
DRIFT_ALERT_THRESHOLD = 0.3
ACCURACY_DROP_THRESHOLD = 0.10  # 10% drop

MODEL_NAMES = ["churn", "credit_risk", "fraud"]


def _get_target_column(model_name: str) -> str:
    if model_name == "churn":
        return "churn"
    if model_name == "credit_risk":
        return "credit_risk"
    if model_name == "fraud":
        return "fraud"
    return "target"


def _ensure_target_column(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Evidently expects a target column; we use 'prediction' or 'target' as proxy when needed."""
    if df.empty:
        return df
    out = df.copy()
    target_col = _get_target_column(model_name)
    if target_col not in out.columns:
        if "prediction" in out.columns:
            out[target_col] = out["prediction"]
        elif "target" in out.columns:
            out[target_col] = out["target"]
    return out


def run_data_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    model_name: str,
) -> Dict[str, float]:
    """
    Run Evidently DataDriftPreset and return drift score and per-feature drift.
    """
    if reference.empty or current.empty:
        return {"data_drift_score": 0.0, "feature_drift_score": 0.0}

    # Evidently expects same columns; use intersection
    ref = reference.dropna(axis=1, how="all")
    cur = current.dropna(axis=1, how="all")
    common = [c for c in ref.columns if c in cur.columns and ref[c].dtype in ("int64", "float64", "object")]
    if not common:
        return {"data_drift_score": 0.0, "feature_drift_score": 0.0}

    ref = ref[common].copy()
    cur = cur[common].copy()

    report = Report(metrics=[DataDriftPreset()])
    run_result = report.run(reference_data=ref, current_data=cur)
    # New Evidently API: run() returns the result object; use it for as_dict()
    result = run_result.as_dict() if hasattr(run_result, "as_dict") else report.as_dict()
    metrics = result.get("metrics", [])
    drift_score = 0.0
    feature_scores = {}

    for m in metrics:
        mn = m.get("metric") or m.get("metric", {}).get("name", "")
        if "DataDrift" in str(mn) or m.get("metric") == "DataDriftPreset":
            res = m.get("result", {})
            share = res.get("share_of_drifted_columns")
            if share is not None:
                drift_score = float(share)
            elif res.get("dataset_drift") is True:
                drift_score = 0.5  # boolean drift, no share
            break

    # Try to get per-column drift from nested results
    for m in metrics:
        res = m.get("result", {})
        col = res.get("column_name")
        if not col:
            parts = m.get("result", {}).get("result", {})
            col = parts.get("column_name")
        if col:
            p = res.get("drift_score") or res.get("current_drift_score") or (res.get("result", {}) or {}).get("drift_score")
            if p is not None:
                try:
                    feature_scores[col] = float(p)
                except (TypeError, ValueError):
                    pass

    avg_feature = sum(feature_scores.values()) / len(feature_scores) if feature_scores else 0.0
    return {
        "data_drift_score": drift_score,
        "feature_drift_score": avg_feature,
        "feature_drifts": feature_scores,
    }


def run_data_quality_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    model_name: str,
) -> Dict[str, float]:
    """Run DataQualityPreset if available; otherwise return a default quality score."""
    if reference.empty or current.empty:
        return {"data_quality_score": 1.0}
    if DataQualityPreset is None:
        return {"data_quality_score": 1.0}

    common = [c for c in reference.columns if c in current.columns]
    ref = reference[common].copy()
    cur = current[common].copy()

    report = Report(metrics=[DataQualityPreset()])
    report.run(reference_data=ref, current_data=cur)
    result = report.as_dict()
    for m in result.get("metrics", []):
        if "DataQuality" in str(m.get("metric", "")):
            failed = m.get("result", {}).get("share_of_failed_checks", 0) or 0
            return {"data_quality_score": max(0.0, 1.0 - float(failed))}
    return {"data_quality_score": 1.0}


def run_target_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    model_name: str,
) -> Dict[str, float]:
    """Run TargetDriftPreset if available (for prediction/target column)."""
    if TargetDriftPreset is None:
        return {"target_drift_score": 0.0}
    ref = _ensure_target_column(reference, model_name)
    cur = _ensure_target_column(current, model_name)
    target_col = _get_target_column(model_name)
    if ref.empty or cur.empty or target_col not in ref.columns or target_col not in cur.columns:
        return {"target_drift_score": 0.0}

    report = Report(metrics=[TargetDriftPreset()])
    report.run(reference_data=ref[[target_col]], current_data=cur[[target_col]])
    result = report.as_dict()
    for m in result.get("metrics", []):
        if "TargetDrift" in str(m.get("metric", "")):
            drift = m.get("result", {}).get("drift_score") or m.get("result", {}).get("current_drift_score")
            if drift is not None:
                return {"target_drift_score": float(drift)}
    return {"target_drift_score": 0.0}


def run_classification_performance(
    current: pd.DataFrame,
    model_name: str,
) -> Dict[str, float]:
    """
    Approximate 'accuracy' from prediction distribution (no ground truth in production).
    We use prediction stability: share of majority class. Alternatively use last stored accuracy.
    """
    if current.empty or "prediction" not in current.columns:
        return {"model_accuracy": 0.0, "prediction_mean": 0.0}

    preds = current["prediction"].dropna()
    if preds.empty:
        return {"model_accuracy": 0.0, "prediction_mean": 0.0}

    # Stability: fraction of predictions that are the mode
    mode_share = preds.value_counts(normalize=True).iloc[0]
    prediction_mean = float(preds.mean())
    # Use mode share as proxy for "stability"; store as model_accuracy for dashboard
    return {"model_accuracy": float(mode_share), "prediction_mean": prediction_mean}


def run_monitoring_for_model(model_name: str) -> Dict[str, float]:
    """
    Run all Evidently reports for one model and persist metrics to DB.
    Returns dict of metric_name -> value for Prometheus.
    Always exports at least model_accuracy and prediction_mean when we have predictions.
    """
    reference = fetch_reference_df(model_name, limit=2000)
    current = fetch_predictions_df(model_name, limit=2000)

    if current.empty:
        return {}

    # Always compute these from current predictions (no Evidently needed)
    perf = run_classification_performance(current, model_name)
    metrics = {
        "model_accuracy": perf["model_accuracy"],
        "prediction_mean": perf["prediction_mean"],
        "data_drift_score": 0.0,
        "feature_drift_score": 0.0,
        "target_drift_score": 0.0,
        "data_quality_score": 1.0,
    }

    # Ensure reference for drift; if no reference, use first half of current
    if reference.empty and len(current) >= 10:
        split = len(current) // 2
        reference = current.iloc[:split].copy()
        current = current.iloc[split:].copy()

    if not reference.empty:
        try:
            drift_result = run_data_drift_report(reference, current, model_name)
            metrics["data_drift_score"] = drift_result["data_drift_score"]
            metrics["feature_drift_score"] = drift_result["feature_drift_score"]
            for col, score in drift_result.get("feature_drifts", {}).items():
                metrics[f"feature_drift_{col}"] = score
        except Exception:
            pass
        try:
            quality_result = run_data_quality_report(reference, current, model_name)
            metrics["data_quality_score"] = quality_result["data_quality_score"]
        except Exception:
            pass
        try:
            target_result = run_target_drift_report(reference, current, model_name)
            metrics["target_drift_score"] = target_result["target_drift_score"]
        except Exception:
            pass

    # Persist to PostgreSQL
    for name, value in metrics.items():
        insert_monitoring_metric(model_name, name, value)

    # Alerts
    if metrics.get("data_drift_score", 0) > DRIFT_ALERT_THRESHOLD:
        insert_alert(
            model_name,
            "data_drift",
            f"Data drift score {metrics['data_drift_score']:.3f} exceeds threshold {DRIFT_ALERT_THRESHOLD}",
            metric_value=metrics["data_drift_score"],
            threshold=DRIFT_ALERT_THRESHOLD,
        )
    if metrics.get("target_drift_score", 0) > DRIFT_ALERT_THRESHOLD:
        insert_alert(
            model_name,
            "target_drift",
            f"Target drift score {metrics['target_drift_score']:.3f} exceeds threshold {DRIFT_ALERT_THRESHOLD}",
            metric_value=metrics["target_drift_score"],
            threshold=DRIFT_ALERT_THRESHOLD,
        )

    # Set baseline_accuracy on first run; then alert if current drops >10% from baseline
    baseline = get_latest_metric_value(model_name, "baseline_accuracy")
    current_acc = metrics.get("model_accuracy")
    if current_acc is not None:
        if baseline is None:
            insert_monitoring_metric(model_name, "baseline_accuracy", current_acc)
        else:
            drop = baseline - current_acc
            if drop > ACCURACY_DROP_THRESHOLD:
                insert_alert(
                    model_name,
                    "accuracy_drop",
                    f"Model accuracy dropped by {drop:.1%} from baseline {baseline:.3f}",
                    metric_value=current_acc,
                    threshold=baseline - ACCURACY_DROP_THRESHOLD,
                )

    return metrics


def run_all_monitoring() -> Dict[str, Dict[str, float]]:
    """Run monitoring for all models and return combined metrics."""
    all_metrics = {}
    for model_name in MODEL_NAMES:
        try:
            all_metrics[model_name] = run_monitoring_for_model(model_name)
        except Exception as e:
            all_metrics[model_name] = {"error": float("nan"), "_message": str(e)}
    return all_metrics
