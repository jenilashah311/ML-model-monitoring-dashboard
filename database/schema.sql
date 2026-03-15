-- ML Model Monitoring Dashboard - PostgreSQL Schema
-- Run this script to create required tables

-- Predictions: stores every prediction from the API
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    input_features JSONB NOT NULL,
    prediction JSONB NOT NULL,
    timestamp TIMESTAMPTZ DEFAULT NOW(),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_model_name ON predictions(model_name);
CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions(timestamp);

-- Reference data: baseline/reference dataset for drift comparison
CREATE TABLE IF NOT EXISTS reference_data (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    features JSONB NOT NULL,
    target JSONB,
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_reference_data_model_name ON reference_data(model_name);

-- Monitoring metrics: Evidently and custom metrics over time
CREATE TABLE IF NOT EXISTS monitoring_metrics (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    metric_name VARCHAR(128) NOT NULL,
    metric_value DOUBLE PRECISION NOT NULL,
    metadata JSONB,
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_monitoring_metrics_model_name ON monitoring_metrics(model_name);
CREATE INDEX IF NOT EXISTS idx_monitoring_metrics_metric_name ON monitoring_metrics(metric_name);
CREATE INDEX IF NOT EXISTS idx_monitoring_metrics_timestamp ON monitoring_metrics(timestamp);

-- Alerts: triggered when thresholds are exceeded
CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    alert_type VARCHAR(64) NOT NULL,
    message TEXT,
    metric_value DOUBLE PRECISION,
    threshold DOUBLE PRECISION,
    timestamp TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_alerts_model_name ON alerts(model_name);
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
