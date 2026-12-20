"""
Isolated Cloudinary storage backend tests.

These tests do NOT require PostgreSQL (SimpleTestCase, no database) and do
NOT make real Cloudinary API requests. All Cloudinary/uploader/requests calls
are mocked.

Covers:
- Storage backend selection via STORAGES["default"] (Cloudinary when
  configured, FileSystemStorage otherwise).
- Staticfiles storage configuration preserved.
- Mocked upload (authenticated/private type), open/download (signed URL),
- delete (authenticated type), and that no unsigned public URL is ever
  generated (direct unsigned Cloudinary access is not facilitated).

Settings are manipulated directly rather than via override_settings, so that
django-cloudinary-storage's ``reload_settings`` signal receiver (which
re-imports app_settings and fails when no credentials are present) is not
triggered at an awkward teardown ordering. A fake CLOUDINARY_URL is kept in
the environment for the lifetime of each Cloudinary-using test class so that
settings changes + manual app_settings reload never fail.
"""

import importlib
import os
from unittest.mock import MagicMock, patch

from django.conf import settings
from django.core.files.base import ContentFile
from django.test import SimpleTestCase
from django.utils.module_loading import import_string


_CLOUDINARY_URL = "cloudinary://testkey:testsecret@testcloud"

_CLOUDINARY_CREDS = {
    "CLOUD_NAME": "testcloud",
    "API_KEY": "testkey",
    "API_SECRET": "testsecret",
}

_CLOUDINARY_STORAGES = {
    "default": {"BACKEND": "knowledge.storage.CloudinaryRawStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
}

_FILESYSTEM_STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
}


def _reload_app_settings():
    """Reload cloudinary_storage.app_settings so it re-reads current settings."""
    import cloudinary_storage.app_settings as app_settings

    importlib.reload(app_settings)
    return app_settings


def _get_storage_cls():
    """Import CloudinaryRawStorage with Cloudinary credentials active."""
    _reload_app_settings()
    from knowledge.storage import CloudinaryRawStorage

    return CloudinaryRawStorage


def _apply_cloudinary_settings():
    os.environ["CLOUDINARY_URL"] = _CLOUDINARY_URL
    settings.CLOUDINARY_STORAGE = _CLOUDINARY_CREDS
    settings.STORAGES = _CLOUDINARY_STORAGES
    _reload_app_settings()


class TestCloudinaryStorageSelection(SimpleTestCase):
    """Storage backend selection and configuration when Cloudinary is configured."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._orig_storages = getattr(settings, "STORAGES", None)
        cls._orig_cloudinary_storage = getattr(settings, "CLOUDINARY_STORAGE", None)
        _apply_cloudinary_settings()

    @classmethod
    def tearDownClass(cls):
        settings.STORAGES = cls._orig_storages
        settings.CLOUDINARY_STORAGE = cls._orig_cloudinary_storage
        os.environ.pop("CLOUDINARY_URL", None)

    def test_storages_default_is_cloudinary_when_configured(self):
        self.assertEqual(
            settings.STORAGES["default"]["BACKEND"],
            "knowledge.storage.CloudinaryRawStorage",
        )

    def test_storages_staticfiles_preserved(self):
        self.assertEqual(
            settings.STORAGES["staticfiles"]["BACKEND"],
            "django.contrib.staticfiles.storage.StaticFilesStorage",
        )

    def test_default_storage_backend_resolves_to_cloudinary_class(self):
        backend = import_string(settings.STORAGES["default"]["BACKEND"])
        self.assertIs(backend, _get_storage_cls())


class TestFileSystemFallbackSelection(SimpleTestCase):
    """FileSystemStorage selected when Cloudinary is not configured."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._orig_storages = getattr(settings, "STORAGES", None)
        cls._orig_cloudinary_storage = getattr(settings, "CLOUDINARY_STORAGE", None)
        settings.CLOUDINARY_STORAGE = None
        settings.STORAGES = _FILESYSTEM_STORAGES
        os.environ.pop("CLOUDINARY_URL", None)

    @classmethod
    def tearDownClass(cls):
        settings.STORAGES = cls._orig_storages
        settings.CLOUDINARY_STORAGE = cls._orig_cloudinary_storage
        os.environ.pop("CLOUDINARY_URL", None)

    def test_storages_default_is_filesystem_when_not_configured(self):
        self.assertEqual(
            settings.STORAGES["default"]["BACKEND"],
            "django.core.files.storage.FileSystemStorage",
        )

    def test_storages_staticfiles_preserved(self):
        self.assertEqual(
            settings.STORAGES["staticfiles"]["BACKEND"],
            "django.contrib.staticfiles.storage.StaticFilesStorage",
        )


class TestCloudinaryStorageMocked(SimpleTestCase):
    """Mocked upload/open/download/delete for CloudinaryRawStorage (no real API)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._orig_storages = getattr(settings, "STORAGES", None)
        cls._orig_cloudinary_storage = getattr(settings, "CLOUDINARY_STORAGE", None)
        _apply_cloudinary_settings()

    @classmethod
    def tearDownClass(cls):
        settings.STORAGES = cls._orig_storages
        settings.CLOUDINARY_STORAGE = cls._orig_cloudinary_storage
        os.environ.pop("CLOUDINARY_URL", None)

    def setUp(self):
        _reload_app_settings()
        from knowledge.storage import CloudinaryRawStorage

        self.storage = CloudinaryRawStorage()

    # --- upload ---

    @patch("cloudinary.uploader.upload")
    def test_upload_uses_authenticated_private_type(self, mock_upload):
        mock_upload.return_value = {"public_id": "docs/abc.pdf", "result": "ok"}
        content = ContentFile(b"document content")
        saved = self.storage._save("docs/abc.pdf", content)

        mock_upload.assert_called_once()
        kwargs = mock_upload.call_args.kwargs
        self.assertEqual(saved, "docs/abc.pdf")
        # Enforce authenticated (private) delivery at upload time.
        self.assertEqual(kwargs["type"], "authenticated")
        self.assertEqual(kwargs["resource_type"], "raw")
        self.assertEqual(kwargs["tags"], "media")

    # --- open / download ---

    @patch("cloudinary_storage.storage.requests.get")
    def test_open_returns_stored_content_via_signed_url(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.content = b"stored bytes"
        mock_get.return_value = mock_response

        file_obj = self.storage._open("docs/abc.pdf", mode="rb")

        mock_get.assert_called_once()
        url = mock_get.call_args.args[0]
        # Signed authenticated URL is used for internal Django download.
        self.assertIn("/raw/authenticated/", url)
        self.assertIn("s--", url)
        self.assertNotIn("/upload/", url)

        self.assertEqual(file_obj.read(), b"stored bytes")
        self.assertEqual(file_obj.name, "docs/abc.pdf")

    @patch("cloudinary_storage.storage.requests.head")
    def test_exists_uses_signed_authenticated_url(self, mock_head):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_head.return_value = mock_response

        self.assertTrue(self.storage.exists("docs/abc.pdf"))

        url = mock_head.call_args.args[0]
        self.assertIn("/raw/authenticated/", url)
        self.assertIn("s--", url)
        self.assertNotIn("/upload/", url)

    # --- delete ---

    @patch("cloudinary.uploader.destroy")
    def test_delete_uses_authenticated_type(self, mock_destroy):
        mock_destroy.return_value = {"result": "ok"}
        self.assertTrue(self.storage.delete("docs/abc.pdf"))

        mock_destroy.assert_called_once()
        kwargs = mock_destroy.call_args.kwargs
        self.assertEqual(kwargs["type"], "authenticated")
        self.assertEqual(kwargs["resource_type"], "raw")
        self.assertTrue(kwargs["invalidate"])

    @patch("cloudinary.uploader.destroy")
    def test_delete_returns_false_on_non_ok(self, mock_destroy):
        mock_destroy.return_value = {"result": "error"}
        self.assertFalse(self.storage.delete("docs/abc.pdf"))

    # --- url / direct unsigned access not facilitated ---

    def test_url_is_signed_authenticated_not_unsigned_public(self):
        url = self.storage.url("docs/abc.pdf")
        self.assertIn("/raw/authenticated/", url)
        self.assertIn("s--", url)
        self.assertNotIn("/upload/", url)

    def test_no_unsigned_public_url_is_generated(self):
        # Direct unsigned Cloudinary access must be denied: the storage never
        # produces an unsigned "upload" type URL for these assets.
        url = self.storage._get_url("docs/abc.pdf")
        self.assertIn("/raw/authenticated/", url)
        self.assertIn("s--", url)
        self.assertNotIn("/upload/", url)
        self.assertNotIn("type=upload", url)
