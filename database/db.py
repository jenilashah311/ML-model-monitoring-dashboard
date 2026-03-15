"""
Database connection and session management for ML Monitoring Dashboard.
Uses PostgreSQL with raw psycopg2 for compatibility with Evidently and simple queries.
"""

import os
from contextlib import contextmanager
from typing import Any, Generator, Optional

import psycopg2
from psycopg2.extras import RealDictCursor

# Default connection string; override via env DATABASE_URL
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/ml_monitoring",
)


@contextmanager
def get_connection():
    """Yield a database connection. Caller must not commit/rollback if using in transaction."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def get_cursor(dict_cursor: bool = True) -> Generator[Any, None, None]:
    """Yield a cursor (default RealDictCursor for dict rows)."""
    with get_connection() as conn:
        cursor_factory = RealDictCursor if dict_cursor else None
        cur = conn.cursor(cursor_factory=cursor_factory)
        try:
            yield cur
        finally:
            cur.close()


def insert_predictions(
    model_name: str,
    input_features: dict,
    prediction: Any,
) -> None:
    """Insert a single prediction record."""
    import json
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO predictions (model_name, input_features, prediction)
                VALUES (%s, %s, %s)
                """,
                (
                    model_name,
                    json.dumps(input_features),
                    json.dumps(prediction) if not isinstance(prediction, (str, int, float)) else json.dumps({"value": prediction}),
                ),
            )


def insert_reference_data(
    model_name: str,
    features: dict,
    target: Optional[Any] = None,
) -> None:
    """Insert reference/baseline row for a model."""
    import json
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO reference_data (model_name, features, target)
                VALUES (%s, %s, %s)
                """,
                (
                    model_name,
                    json.dumps(features),
                    json.dumps(target) if target is not None else None,
                ),
            )


def insert_monitoring_metric(
    model_name: str,
    metric_name: str,
    metric_value: float,
    metadata: Optional[dict] = None,
) -> None:
    """Insert a single monitoring metric."""
    import json
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO monitoring_metrics (model_name, metric_name, metric_value, metadata)
                VALUES (%s, %s, %s, %s)
                """,
                (model_name, metric_name, metric_value, json.dumps(metadata or {})),
            )


def insert_alert(
    model_name: str,
    alert_type: str,
    message: str,
    metric_value: Optional[float] = None,
    threshold: Optional[float] = None,
) -> None:
    """Insert an alert record."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO alerts (model_name, alert_type, message, metric_value, threshold)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (model_name, alert_type, message, metric_value, threshold),
            )


def fetch_predictions_df(model_name: str, limit: int = 10000):
    """Fetch recent predictions as a pandas DataFrame for Evidently."""
    import pandas as pd
    import json
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT id, model_name, input_features, prediction, timestamp
            FROM predictions
            WHERE model_name = %s
            ORDER BY timestamp DESC
            LIMIT %s
            """,
            (model_name, limit),
        )
        rows = cur.fetchall()
    if not rows:
        return pd.DataFrame()
    # Normalize to one row per prediction with flattened features + prediction
    records = []
    for r in rows:
        rec = dict(r["input_features"]) if isinstance(r["input_features"], dict) else json.loads(r["input_features"])
        pred = r["prediction"]
        if isinstance(pred, dict):
            rec["prediction"] = pred.get("value", pred.get("prediction", pred))
        else:
            rec["prediction"] = pred
        rec["timestamp"] = r["timestamp"]
        records.append(rec)
    return pd.DataFrame(records)


def fetch_reference_df(model_name: str, limit: int = 10000):
    """Fetch reference data as DataFrame."""
    import pandas as pd
    import json
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT model_name, features, target
            FROM reference_data
            WHERE model_name = %s
            ORDER BY id DESC
            LIMIT %s
            """,
            (model_name, limit),
        )
        rows = cur.fetchall()
    if not rows:
        return pd.DataFrame()
    records = []
    for r in rows:
        rec = dict(r["features"]) if isinstance(r["features"], dict) else json.loads(r["features"])
        if r.get("target") is not None:
            t = r["target"]
            rec["target"] = t.get("value", t) if isinstance(t, dict) else t
        records.append(rec)
    return pd.DataFrame(records)


def check_schema_ready() -> bool:
    """Return True if DB is reachable and predictions table exists (init_db has run)."""
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM information_schema.tables WHERE table_name = 'predictions'"
                )
                return cur.fetchone() is not None
    except Exception:
        return False


def get_latest_metric_value(model_name: str, metric_name: str) -> Optional[float]:
    """Get the most recent value for a metric (e.g. for baseline accuracy)."""
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT metric_value FROM monitoring_metrics
            WHERE model_name = %s AND metric_name = %s
            ORDER BY timestamp DESC LIMIT 1
            """,
            (model_name, metric_name),
        )
        row = cur.fetchone()
    return float(row["metric_value"]) if row else None
