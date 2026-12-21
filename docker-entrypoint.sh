#!/bin/sh
# Entrypoint for Django web and Celery worker services.
#
# Waits for PostgreSQL and Redis to be ready, collects static files (web only),
# then execs the service command (gunicorn for web, celery for worker).
# It deliberately does NOT run Django migrations automatically — migrations
# must be executed explicitly to avoid unintended production schema changes.
#
# Database readiness is checked via DATABASE_URL (Railway injects this) or via
# individual DATABASE_HOST/PORT/NAME/USER/PASSWORD vars (Docker Compose).
# Redis readiness is checked via CELERY_BROKER_URL/REDIS_URL (Railway) or via
# REDIS_HOST/REDIS_PORT (Docker Compose).
#
# Readiness checks have a maximum retry count and cannot hang forever.

set -e

MAX_RETRIES=30
RETRY_INTERVAL=2

# --- Wait for PostgreSQL ---
if [ -n "${DATABASE_URL:-}" ]; then
    echo "[entrypoint] Waiting for PostgreSQL via DATABASE_URL..."
    retries=0
    until python -c "
import os, psycopg
try:
    conn = psycopg.connect(os.environ['DATABASE_URL'], connect_timeout=3)
    conn.close()
except Exception as exc:
    raise SystemExit(exc)
" 2>/dev/null; do
        retries=$((retries + 1))
        if [ "$retries" -ge "$MAX_RETRIES" ]; then
            echo "[entrypoint] ERROR: PostgreSQL not ready after $((MAX_RETRIES * RETRY_INTERVAL))s — giving up."
            exit 1
        fi
        echo "[entrypoint] PostgreSQL not ready yet — retrying in ${RETRY_INTERVAL}s..."
        sleep "$RETRY_INTERVAL"
    done
    echo "[entrypoint] PostgreSQL is ready."
elif [ -n "${DATABASE_HOST:-}" ]; then
    echo "[entrypoint] Waiting for PostgreSQL at ${DATABASE_HOST}:${DATABASE_PORT:-5432}..."
    retries=0
    until python -c "
import os, psycopg
try:
    conn = psycopg.connect(
        host=os.environ.get('DATABASE_HOST', 'db'),
        port=int(os.environ.get('DATABASE_PORT', '5432')),
        dbname=os.environ.get('DATABASE_NAME', 'postgres'),
        user=os.environ.get('DATABASE_USER', 'postgres'),
        password=os.environ.get('DATABASE_PASSWORD', 'postgres'),
        connect_timeout=3,
    )
    conn.close()
except Exception as exc:
    raise SystemExit(exc)
" 2>/dev/null; do
        retries=$((retries + 1))
        if [ "$retries" -ge "$MAX_RETRIES" ]; then
            echo "[entrypoint] ERROR: PostgreSQL not ready after $((MAX_RETRIES * RETRY_INTERVAL))s — giving up."
            exit 1
        fi
        echo "[entrypoint] PostgreSQL not ready yet — retrying in ${RETRY_INTERVAL}s..."
        sleep "$RETRY_INTERVAL"
    done
    echo "[entrypoint] PostgreSQL is ready."
else
    echo "[entrypoint] No DATABASE_URL or DATABASE_HOST set — skipping PostgreSQL wait."
fi

# --- Wait for Redis ---
if [ -n "${CELERY_BROKER_URL:-}" ]; then
    _REDIS_URL="${CELERY_BROKER_URL}"
elif [ -n "${REDIS_URL:-}" ]; then
    _REDIS_URL="${REDIS_URL}"
else
    _REDIS_URL=""
fi

if [ -n "$_REDIS_URL" ]; then
    echo "[entrypoint] Waiting for Redis via broker URL..."
    export _REDIS_URL
    retries=0
    until python -c "
import os, socket, urllib.parse
url = urllib.parse.urlparse(os.environ.get('_REDIS_URL', ''))
host = url.hostname or 'localhost'
port = url.port or 6379
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(3)
try:
    s.connect((host, port))
finally:
    s.close()
" 2>/dev/null; do
        retries=$((retries + 1))
        if [ "$retries" -ge "$MAX_RETRIES" ]; then
            echo "[entrypoint] ERROR: Redis not ready after $((MAX_RETRIES * RETRY_INTERVAL))s — giving up."
            exit 1
        fi
        echo "[entrypoint] Redis not ready yet — retrying in ${RETRY_INTERVAL}s..."
        sleep "$RETRY_INTERVAL"
    done
    echo "[entrypoint] Redis is ready."
elif [ -n "${REDIS_HOST:-}" ]; then
    echo "[entrypoint] Waiting for Redis at ${REDIS_HOST}:${REDIS_PORT:-6379}..."
    retries=0
    until python -c "
import os, socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(3)
try:
    s.connect((os.environ.get('REDIS_HOST', 'redis'), int(os.environ.get('REDIS_PORT', '6379'))))
finally:
    s.close()
" 2>/dev/null; do
        retries=$((retries + 1))
        if [ "$retries" -ge "$MAX_RETRIES" ]; then
            echo "[entrypoint] ERROR: Redis not ready after $((MAX_RETRIES * RETRY_INTERVAL))s — giving up."
            exit 1
        fi
        echo "[entrypoint] Redis not ready yet — retrying in ${RETRY_INTERVAL}s..."
        sleep "$RETRY_INTERVAL"
    done
    echo "[entrypoint] Redis is ready."
else
    echo "[entrypoint] No CELERY_BROKER_URL/REDIS_URL/REDIS_HOST set — skipping Redis wait."
fi

# --- Collect static files (web service only, not Celery worker) ---
case "$@" in
    *celery*|*worker*)
        echo "[entrypoint] Skipping collectstatic for Celery worker."
        ;;
    *)
        echo "[entrypoint] Collecting static files..."
        python manage.py collectstatic --noinput --clear
        ;;
esac

echo "[entrypoint] Starting application..."
exec "$@"
