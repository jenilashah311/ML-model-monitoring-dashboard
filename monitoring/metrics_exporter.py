"""
Prometheus metrics export for Grafana.
Exposes data_drift_score, feature_drift_score, model_accuracy, prediction_distribution
in Prometheus format. Updated by the monitoring worker after each run.
"""

import time
from prometheus_client import REGISTRY, Gauge, generate_latest, CONTENT_TYPE_LATEST

# Heartbeat: always set when job runs so we can verify Prometheus is scraping
MONITORING_LAST_RUN = Gauge("ml_monitoring_last_run_seconds", "Unix timestamp of last monitoring run")

# Gauges per model: model_name label
DATA_DRIFT_SCORE = Gauge(
    "ml_data_drift_score",
    "Data drift score from Evidently (0-1)",
    ["model_name"],
)
FEATURE_DRIFT_SCORE = Gauge(
    "ml_feature_drift_score",
    "Average feature drift score",
    ["model_name"],
)
TARGET_DRIFT_SCORE = Gauge(
    "ml_target_drift_score",
    "Target/prediction drift score",
    ["model_name"],
)
MODEL_ACCURACY = Gauge(
    "ml_model_accuracy",
    "Model accuracy (or prediction stability proxy)",
    ["model_name"],
)
PREDICTION_MEAN = Gauge(
    "ml_prediction_mean",
    "Mean of predictions (distribution center)",
    ["model_name"],
)
DATA_QUALITY_SCORE = Gauge(
    "ml_data_quality_score",
    "Data quality score from Evidently",
    ["model_name"],
)


def update_metrics(metrics_by_model: dict) -> None:
    """
    Update Prometheus gauges from drift_monitor output.
    metrics_by_model: { "churn": {"data_drift_score": 0.1, ...}, ... }
    """
    MONITORING_LAST_RUN.set(time.time())
    for model_name, metrics in metrics_by_model.items():
        if not metrics or metrics.get("_message") or metrics.get("error") is not None:
            continue
        DATA_DRIFT_SCORE.labels(model_name=model_name).set(metrics.get("data_drift_score", 0))
        FEATURE_DRIFT_SCORE.labels(model_name=model_name).set(metrics.get("feature_drift_score", 0))
        TARGET_DRIFT_SCORE.labels(model_name=model_name).set(metrics.get("target_drift_score", 0))
        MODEL_ACCURACY.labels(model_name=model_name).set(metrics.get("model_accuracy", 0))
        PREDICTION_MEAN.labels(model_name=model_name).set(metrics.get("prediction_mean", 0))
        DATA_QUALITY_SCORE.labels(model_name=model_name).set(metrics.get("data_quality_score", 1))


def get_prometheus_metrics() -> bytes:
    """Return latest metrics in Prometheus text format."""
    return generate_latest(REGISTRY)


def get_content_type() -> str:
    return CONTENT_TYPE_LATEST
