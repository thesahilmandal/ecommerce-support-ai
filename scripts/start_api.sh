#!/usr/bin/env bash
set -euo pipefail

echo "[api-bootstrap] Ensuring intent router model artifact exists..."
if [ ! -f /app/models/intent_router.joblib ]; then
  python -m src.router.train_router
fi

echo "[api-bootstrap] Applying PostgreSQL migrations..."
python -m db.migrate

echo "[api-bootstrap] Seeding idempotent e-commerce demo data..."
python -m db.seed.seed_data

echo "[api-bootstrap] Ingesting BharatKart policy chunks into pgvector..."
python -m src.retrieval.ingest

echo "[api-bootstrap] Starting FastAPI server on 0.0.0.0:8000..."
exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000
