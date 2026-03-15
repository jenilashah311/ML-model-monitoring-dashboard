# ML Model Monitoring Dashboard

A production-ready system to monitor three deployed Scikit-learn models (**Credit Risk**, **Customer Churn**, **Fraud Detection**) for data drift, model performance degradation, and prediction stability using **Evidently AI**, with metrics exported to **Prometheus** and visualized in **Grafana**.

## System Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Client    │────▶│  FastAPI     │────▶│ PostgreSQL  │
│  (curl/UI)  │     │  Prediction  │     │ predictions │
└─────────────┘     │  API :8000   │     │ reference   │
                    └──────────────┘     │ metrics     │
                           │             └──────┬──────┘
                           │                    │
                    ┌──────▼──────┐              │
                    │ Monitoring  │◀─────────────┘
                    │ Worker      │  (fetch data)
                    │ :9090       │
                    │ Evidently   │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐     ┌────────────┐
                    │ Prometheus  │────▶│  Grafana    │
                    │ :9091       │     │  :3000      │
                    └─────────────┘     └─────────────┘
```

- **API**: Serves predictions and writes to PostgreSQL.
- **Monitoring worker**: Runs Evidently (data drift, quality, target drift) on a schedule (default every 30s), stores metrics in PostgreSQL, updates Prometheus gauges, and triggers alerts when drift > 0.3 or accuracy drops > 10%.
- **Prometheus**: Scrapes the worker’s `/metrics` endpoint.
- **Grafana**: Uses Prometheus as datasource and shows the ML monitoring dashboard.

## Tech Stack

- **Python**, **Scikit-learn**, **FastAPI**, **Evidently AI**, **PostgreSQL**, **Docker**, **Grafana**, **Prometheus**

## Project Structure

```
ml-monitoring-dashboard/
├── models/
│   ├── train_models.py      # Train credit, churn, fraud models; save with joblib
│   └── saved_models/        # joblib + feature lists
├── api/
│   ├── main.py              # FastAPI app: POST /predict/churn, /credit, /fraud
│   └── inference.py         # Load models and run inference
├── monitoring/
│   ├── drift_monitor.py     # Evidently reports + alert logic
│   ├── metrics_exporter.py  # Prometheus gauges
│   ├── scheduler.py         # APScheduler (default 30s interval)
│   └── run_worker.py        # HTTP server :9090 + scheduler
├── database/
│   ├── db.py                # PostgreSQL helpers
│   └── schema.sql           # predictions, reference_data, monitoring_metrics, alerts
├── scripts/
│   ├── init_db.py           # Apply schema + seed reference data
│   └── seed_reference_data.py
├── dashboards/
│   └── grafana_dashboard.json
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── prometheus.yml
│   └── grafana provisioning/
├── simulate_drift.py        # Send drifted traffic to trigger alerts
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Local (without Docker)

```bash
# Clone/navigate to project
cd "ML Model Monitoring Dashboard"

# Create virtualenv and install deps
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# Start PostgreSQL (e.g. local install or Docker only for postgres)
# Create database: createdb ml_monitoring
# Set: export DATABASE_URL=postgresql://user:pass@localhost:5432/ml_monitoring

# Train models (writes to models/saved_models/)
python models/train_models.py

# Apply schema and seed reference data
python scripts/init_db.py

# Start API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# In another terminal: start monitoring worker (metrics on :9090)
python monitoring/run_worker.py

# Optional: run Prometheus and Grafana locally and point them at localhost:9090 and your Prometheus.
```

### 2. Docker (recommended)

From the **project root** (parent of `docker/`):

```bash
docker-compose -f docker/docker-compose.yml up --build
```

This starts:

- **PostgreSQL** on `localhost:5433` (mapped to 5433 to avoid clashing with a local Postgres on 5432)
- **Init** (runs schema + seed reference data once)
- **API** on `http://localhost:8000`
- **Monitoring worker** on `http://localhost:9090` (Prometheus scrape target)
- **Prometheus** on `http://localhost:9091`
- **Grafana** on `http://localhost:3002` (admin / admin). Port 3002 is used to avoid conflict with other apps on 3000; change in `docker/docker-compose.yml` if needed.

## How to Run the API

- Health: `GET http://localhost:8000/health`
- Predictions: `POST http://localhost:8000/predict/churn`, `/predict/credit`, `/predict/fraud` with JSON body.

## Example API Requests

**Churn**

```bash
curl -X POST http://localhost:8000/predict/churn \
  -H "Content-Type: application/json" \
  -d '{
    "age": 42,
    "tenure": 5,
    "balance": 12000,
    "num_products": 2,
    "has_credit_card": 1,
    "is_active_member": 1
  }'
```

**Credit risk**

```bash
curl -X POST http://localhost:8000/predict/credit \
  -H "Content-Type: application/json" \
  -d '{
    "income": 50000,
    "age": 35,
    "debt_ratio": 0.3,
    "num_credit_lines": 5,
    "num_dependents": 2
  }'
```

**Fraud**

```bash
curl -X POST http://localhost:8000/predict/fraud \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 150,
    "time_of_day": 14,
    "num_transactions_today": 3,
    "distance_from_home": 5.0
  }'
```

Each request is stored in PostgreSQL (`predictions` table) and used by the monitoring worker for drift and performance metrics.

## How to View Grafana Dashboards

1. Open **http://localhost:3002** and log in with **admin** / **admin**.
2. Go to **Dashboards** → **ML Model Monitoring Dashboard** (or the provisioned dashboard name).
3. Panels include:
   - **Model Accuracy Over Time** (stability proxy)
   - **Data Drift Score** (alert if > 0.3)
   - **Feature Drift Score**
   - **Prediction Distribution (Mean)**
   - **Target Drift Score**
   - **Data Quality Score**

Prometheus is pre-provisioned as the datasource. The monitoring worker must be running so that metrics are scraped and available in Grafana.

## Alerts

- **Drift**: If `data_drift_score` or `target_drift_score` > **0.3**, an alert is written to the `alerts` table and can be seen in the DB and (if configured) in Grafana.
- **Accuracy**: If model accuracy (stability proxy) drops by more than **10%** from the baseline (first run), an alert is logged.

Alerts are stored in PostgreSQL (`alerts` table). You can add Grafana alerting on the same metrics if desired.

## Real data (load reference from CSV)

To load reference (baseline) data from your own CSV, the **PostgreSQL database `ml_monitoring` must exist** (start the stack first).

**If you see** `database "ml_monitoring" does not exist` or connection errors:

1. Start the stack: `docker compose -f docker/docker-compose.yml up -d` and wait for `init_db` to finish.
2. Then either:
   - **On your machine:** `export DATABASE_URL=postgresql://postgres:postgres@localhost:5433/ml_monitoring` (stack Postgres is on port **5433**) and run the script again, or
   - **Inside Docker:**  
     `docker compose -f docker/docker-compose.yml run --rm -v "$(pwd):/app" -w /app api python scripts/load_real_reference_data.py --model churn --csv data/churn_reference.csv --clear`

See `data/README_REAL_DATA.md` (if present) for CSV column requirements and `send_real_predictions.py` for sending prediction traffic from CSV.

## Simulate Drift

To generate drifted traffic and test alerts:

```bash
# Ensure API is running (e.g. docker-compose up or uvicorn)
export API_URL=http://localhost:8000
python simulate_drift.py
```

Then wait for the next monitoring run (default every 30s) and check Grafana and the `alerts` table.

## Database Tables

- **predictions**: `id`, `model_name`, `input_features` (JSONB), `prediction` (JSONB), `timestamp`
- **reference_data**: `id`, `model_name`, `features` (JSONB), `target` (JSONB), `timestamp`
- **monitoring_metrics**: `id`, `model_name`, `metric_name`, `metric_value`, `metadata`, `timestamp`
- **alerts**: `id`, `model_name`, `alert_type`, `message`, `metric_value`, `threshold`, `timestamp`

## License

MIT.
