FROM python:3.11-slim

# OpenMP runtime needed by scikit-learn / ONNX Runtime / CPU PyTorch on slim images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy official uv binary for deterministic, locked dependency installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/app/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1. Install locked runtime dependencies first for optimal Docker layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Copy application source, migrations, policy data, router dataset, UI, and entrypoint
COPY src ./src
COPY db ./db
COPY ui ./ui
COPY data/policies ./data/policies
COPY data/router ./data/router
COPY scripts/start_api.sh ./scripts/start_api.sh

RUN chmod +x /app/scripts/start_api.sh \
    && mkdir -p /app/models /app/.cache/huggingface \
    && python -m src.router.train_router

EXPOSE 8000 8501

CMD ["/app/scripts/start_api.sh"]
