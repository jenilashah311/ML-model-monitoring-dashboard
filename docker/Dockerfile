# ML Model Monitoring Dashboard - API and Monitoring Worker
FROM python:3.11-slim

WORKDIR /app

# Install system deps for psycopg2
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Train models so saved_models/ is populated
RUN python models/train_models.py

ENV PYTHONPATH=/app
ENV DATABASE_URL=postgresql://postgres:postgres@postgres:5432/ml_monitoring

# Default: run API (overridden in docker-compose for worker)
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
