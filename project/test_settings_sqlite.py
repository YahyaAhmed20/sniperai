"""
Test settings for isolated SQLite in-memory testing.

This settings module is used ONLY for running Django tests. It:
- Uses SQLite in-memory database (:memory:)
- Excludes PostgreSQL-dependent apps (knowledge, conversations, agents)
- Uses locmem email backend (no real emails sent)
- Does NOT connect to Railway production database
- Does NOT use TEST_DATABASE_URL

No credentials are printed or logged.
"""

from project.settings import *  # noqa: F401,F403

# ---------------------------------------------------------------------------
# Isolated test database configuration (SQLite in-memory)
# ---------------------------------------------------------------------------
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": ":memory:",
    }
}

# ---------------------------------------------------------------------------
# Exclude PostgreSQL-dependent apps
# ---------------------------------------------------------------------------
INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "core",
    "accounts",
    "organizations",
]

# ---------------------------------------------------------------------------
# Override URL config to exclude PostgreSQL-dependent URL patterns
# knowledge, conversations, agents URLs import pgvector-dependent models
# ---------------------------------------------------------------------------
ROOT_URLCONF = "project.test_urls_sqlite"

# ---------------------------------------------------------------------------
# Email backend for testing (in-memory, no real emails)
# ---------------------------------------------------------------------------
EMAIL_BACKEND = "django.core.mail.backends.locmem.EmailBackend"
DEFAULT_FROM_EMAIL = "test@example.com"

# ---------------------------------------------------------------------------
# Disable HTTPS redirect in tests so test client HTTP requests are not
# redirected to HTTPS (which caused 301 responses).
# ---------------------------------------------------------------------------
SECURE_SSL_REDIRECT = False
SESSION_COOKIE_SECURE = False
CSRF_COOKIE_SECURE = False

# ---------------------------------------------------------------------------
# Canonical application base URL for invitation email links.
# Prevents arbitrary Host headers from affecting generated URLs.
# ---------------------------------------------------------------------------
APP_BASE_URL = "http://testserver"
