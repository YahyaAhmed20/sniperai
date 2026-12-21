"""
Test URL configuration for isolated SQLite testing.

Excludes URL patterns from PostgreSQL-dependent apps:
- knowledge (imports pgvector-dependent models)
- conversations (imports knowledge models)
- agents (imports knowledge models)

Only includes URL patterns safe for SQLite in-memory testing.
"""

from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("core.urls")),
    path("accounts/", include("accounts.urls")),
    path("organizations/", include("organizations.urls")),
    path("i18n/", include("django.conf.urls.i18n")),
]
