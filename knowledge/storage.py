"""
Cloudinary storage backend for document assets.

Uses Cloudinary RawMediaCloudinaryStorage for PDF/TXT/MD raw files.
Falls back to Django's FileSystemStorage when Cloudinary is not configured
(import-level fallback handled by settings; this module defines the
Cloudinary-backed class only).
"""

import os

import cloudinary.uploader
from cloudinary.utils import cloudinary_url
from cloudinary_storage.storage import RawMediaCloudinaryStorage


class CloudinaryRawStorage(RawMediaCloudinaryStorage):
    """Cloudinary storage for raw document assets (PDF, TXT, MD).

    Stores files as Cloudinary raw assets (resource_type="raw").
    Django's FileField delegates all read/write/delete/exists operations
    to this backend, so both the web process and Celery workers access the
    same Cloudinary assets.

    Security:
      - Assets are uploaded with Cloudinary storage type ``authenticated``,
        so they are private by default: direct unsigned Cloudinary URLs are
        rejected by Cloudinary and are never returned by :meth:`url`.
      - Downloads are proxied through Django's ``document_download`` view,
        which enforces tenant authorization before streaming content.
      - Signed URLs are generated internally (via :meth:`_get_url`) so
        Django can read/delete authenticated assets; these are server-side
        signed URLs and are not published to clients.
      - Original filenames are preserved via Document.original_filename;
        the Cloudinary public_id is a UUID-based tenant-scoped path.
    """

    def _upload(self, name, content):
        options = {
            "use_filename": True,
            "resource_type": self._get_resource_type(name),
            "tags": self.TAG,
            # Enforce authenticated (private) delivery at upload time so
            # direct unsigned Cloudinary access to these assets is denied.
            "type": "authenticated",
        }
        folder = os.path.dirname(name)
        if folder:
            options["folder"] = folder
        return cloudinary.uploader.upload(content, **options)

    def _get_url(self, name):
        name = self._prepend_prefix(name)
        url, _ = cloudinary_url(
            name,
            resource_type=self._get_resource_type(name),
            type="authenticated",
            sign_url=True,
            force_version=False,

        )
        return url

    def delete(self, name):
        response = cloudinary.uploader.destroy(
            name,
            invalidate=True,
            resource_type=self._get_resource_type(name),
            # Destroy the authenticated asset (not a public "upload" asset).
            type="authenticated",
        )
        return response["result"] == "ok"
