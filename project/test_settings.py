"""
Test settings for isolated test database.

This settings module is used ONLY for running Django tests. It requires the
TEST_DATABASE_URL environment variable to point to a PostgreSQL test database
named exactly 'test_ai_knowledge' on a PostgreSQL server separate from or
shared with production. The same server (host and port) as production is
allowed, but the database name must be 'test_ai_knowledge'.

Django's test runner will use DATABASES['default']['TEST']['NAME'] as the
actual test database name if set.

If TEST_DATABASE_URL is not set, importing this settings module raises
ImproperlyConfigured with a clear message. Tests never silently fall back to
the production database.

No credentials are printed or logged.
"""

from project.settings import *  # noqa: F401,F403

import os
from urllib.parse import urlparse, unquote

from django.core.exceptions import ImproperlyConfigured

# Capture production database settings BEFORE overriding DATABASES below.
# Production credentials are never printed, logged, or reused in the test
# DATABASES configuration.
_PRODUCTION_DB = DATABASES.get("default", {})

# ---------------------------------------------------------------------------
# Isolated test database configuration
# ---------------------------------------------------------------------------
# TEST_DATABASE_URL is required. It must point to a PostgreSQL database
# named exactly 'test_ai_knowledge'. The same server (host and port) as
# production is allowed.
# Example: postgres://user:pass@viaduct.proxy.rlwy.net:43811/test_ai_knowledge
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")

if not TEST_DATABASE_URL or not TEST_DATABASE_URL.strip():
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL environment variable is required to run tests. "
        "Set it to an isolated PostgreSQL test database URL (not the "
        "production 'railway' database)."
    )

# Parse the URL and extract components inside a single error-handling block
# so any malformed URL (bad scheme, invalid port, missing host, etc.) raises
# a generic ImproperlyConfigured without leaking connection details.
try:
    parsed = urlparse(TEST_DATABASE_URL)
    scheme = parsed.scheme
    url_host = parsed.hostname
    url_port = parsed.port
    # Decode percent-encoding and strip trailing slashes to prevent bypass
    # of the database name check via URL encoding tricks.
    raw_path = parsed.path.lstrip("/") if parsed.path else ""
    db_name = unquote(raw_path).rstrip("/")
except ValueError:
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL is not a valid database connection URL."
    )
except Exception:
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL is not a valid database connection URL."
    )

if scheme not in ("postgres", "postgresql"):
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL must use the postgres:// or postgresql:// scheme."
    )

# An explicit hostname is required; refuse URLs without one.
if not url_host:
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL must include an explicit database server hostname."
    )

if not db_name:
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL must include a database name in the path."
    )

# The database name from the URL must be exactly 'test_ai_knowledge'. Any
# other name is rejected with a generic message that leaks no connection
# details.
if db_name != "test_ai_knowledge":
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL database name is not allowed for testing."
    )

# The production database name must never be used as the test database.
if db_name == _PRODUCTION_DB.get("NAME", ""):
    raise ImproperlyConfigured(
        "TEST_DATABASE_URL database name is not allowed for testing."
    )

# The actual test database name Django will use is forced to
# 'test_ai_knowledge', which is distinct from the production database name.
TEST_DB_NAME = "test_ai_knowledge"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": TEST_DB_NAME,
        "USER": parsed.username or "postgres",
        "PASSWORD": parsed.password or "",
        "HOST": url_host,
        "PORT": str(url_port or 5432),
        "TEST": {
            "NAME": TEST_DB_NAME,
        },
    }
}
