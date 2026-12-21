# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DJANGO_SETTINGS_MODULE=project.settings

# System dependencies: gcc/libpq-dev for psycopg, postgresql-client for health checks,
# curl for web healthcheck, ca-certificates for outbound TLS.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        postgresql-client \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer caching).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project code.
COPY . .

# Static files are collected at container startup by docker-entrypoint.sh,
# which requires SECRET_KEY at runtime (not build time). Do not collect
# static here to avoid baking secrets into the image or failing builds.

# Non-root application user.
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /bin/sh appuser \
    && chown -R appuser:appuser /app
USER appuser

# Entrypoint waits for Postgres/Redis, collects static, then execs the CMD.
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

ENTRYPOINT ["/docker-entrypoint.sh"]
# Default command (web): gunicorn. Overridden by celery-worker service.
CMD ["gunicorn", "project.wsgi", "--bind", "0.0.0.0:8000", "--workers", "1", "--timeout", "120"]
