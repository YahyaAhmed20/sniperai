# Gunicorn configuration for AI Knowledge Assistant — production WSGI server.
#
# Usage:
#   gunicorn -c gunicorn.conf.py project.wsgi
#
# All values are overridable via environment variables. No secrets are stored
# in this file.

import os

# ---------------------------------------------------------------------------
# Server socket
# ---------------------------------------------------------------------------

bind = os.environ.get("GUNICORN_BIND", "0.0.0.0:8000")
backlog = int(os.environ.get("GUNICORN_BACKLOG", "200"))

# ---------------------------------------------------------------------------
# Worker processes
# ---------------------------------------------------------------------------

workers = int(os.environ.get("GUNICORN_WORKERS", "2"))
worker_class = os.environ.get("GUNICORN_WORKER_CLASS", "sync")
worker_connections = int(os.environ.get("GUNICORN_WORKER_CONNECTIONS", "1000"))
max_requests = int(os.environ.get("GUNICORN_MAX_REQUESTS", "1000"))
max_requests_jitter = int(os.environ.get("GUNICORN_MAX_REQUESTS_JITTER", "50"))
preload_app = os.environ.get("GUNICORN_PRELOAD_APP", "true").lower() in ("true", "1", "yes")

# ---------------------------------------------------------------------------
# Timeouts
# ---------------------------------------------------------------------------

timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))
graceful_timeout = int(os.environ.get("GUNICORN_GRACEFUL_TIMEOUT", "30"))
keepalive = int(os.environ.get("GUNICORN_KEEPALIVE", "5"))

# ---------------------------------------------------------------------------
# Logging (stdout/stderr for container capture)
# ---------------------------------------------------------------------------

accesslog = os.environ.get("GUNICORN_ACCESS_LOG", "-")
errorlog = os.environ.get("GUNICORN_ERROR_LOG", "-")
loglevel = os.environ.get("GUNICORN_LOG_LEVEL", "info")
access_log_format = (
    '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s "%(f)s" "%(a)s" %(D)s'
)

# ---------------------------------------------------------------------------
# Process naming
# ---------------------------------------------------------------------------

proc_name = os.environ.get("GUNICORN_PROC_NAME", "sniperai")

# ---------------------------------------------------------------------------
# Server hooks
# ---------------------------------------------------------------------------

def on_starting(server):
    server.log.info("Starting Gunicorn master for sniperai")

def on_reload(server):
    server.log.info("Reloading Gunicorn master for sniperai")

def worker_int(worker):
    worker.log.info("Worker received INT or QUIT signal")

def pre_fork(server, worker):
    server.log.info("Worker spawned (pid: %s)", worker.pid)

def post_worker_init(worker):
    worker.log.info("Worker initialized (pid: %s)", worker.pid)
