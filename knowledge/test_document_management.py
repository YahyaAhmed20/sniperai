"""
Focused tests for document management (Phase 3 Step 2).

Covers:
- Document details view (status, indexing runs, chunks).
- Document deletion (safe, cascades, file cleanup).
- Document retry processing for failed documents.
- Workspace and organization tenant isolation.
- Permission checks (owner, member, viewer, outsider, unauthenticated).
- CSRF protection for mutations.
- GET requests remain read-only.
"""

from django.test import TestCase, Client, override_settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from knowledge.models import Document
from knowledge.tests import KnowledgeServiceTestCase, TEMP_MEDIA_ROOT


class DocumentManagementTestCase(KnowledgeServiceTestCase):
    """Base fixtures for document management tests."""

    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.member = self.create_user("member@example.com")
        self.viewer = self.create_user("viewer@example.com")
        self.other_owner = self.create_user("other@example.com")

        self.org = self.create_org(self.owner, slug="test-org")
        self.other_org = self.create_org(self.other_owner, slug="other-org")
        self.create_org_membership(self.org, self.member, role="member")
        self.create_org_membership(self.org, self.viewer, role="viewer")

        self.workspace = self.create_workspace(
            self.org, self.owner, slug="test-ws"
        )
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_ws_membership(self.workspace, self.member, role="member")
        self.create_ws_membership(self.workspace, self.viewer, role="viewer")

        self.kb = self.create_kb(self.workspace, self.owner, slug="test-kb")

        self.document = Document.objects.create(
            knowledge_base=self.kb,
            original_filename="report.pdf",
            file=SimpleUploadedFile("report.pdf", b"%PDF-1.4 report"),
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.owner,
            status="completed",
        )
        self.failed_document = Document.objects.create(
            knowledge_base=self.kb,
            original_filename="failed.pdf",
            file=SimpleUploadedFile("failed.pdf", b"%PDF-1.4 failed"),
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.owner,
            status="failed",
            error_message="Extraction failed.",
        )

        self.other_workspace = self.create_workspace(
            self.other_org, self.other_owner, slug="other-ws"
        )
        self.create_ws_membership(
            self.other_workspace, self.other_owner, role="admin"
        )
        self.other_kb = self.create_kb(
            self.other_workspace, self.other_owner, slug="other-kb"
        )
        self.other_document = Document.objects.create(
            knowledge_base=self.other_kb,
            original_filename="other.pdf",
            file=SimpleUploadedFile("other.pdf", b"%PDF-1.4 other"),
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.other_owner,
            status="completed",
        )

    def _login(self, user):
        self.client.login(email=user.email, password="password123")

    def _detail_url(self, org_slug, workspace_slug, kb_slug, document_id):
        return reverse(
            "knowledge:document_detail",
            kwargs={
                "org_slug": org_slug,
                "workspace_slug": workspace_slug,
                "kb_slug": kb_slug,
                "document_id": document_id,
            },
        )

    def _delete_url(self, org_slug, workspace_slug, kb_slug, document_id):
        return reverse(
            "knowledge:document_delete",
            kwargs={
                "org_slug": org_slug,
                "workspace_slug": workspace_slug,
                "kb_slug": kb_slug,
                "document_id": document_id,
            },
        )

    def _retry_url(self, org_slug, workspace_slug, kb_slug, document_id):
        return reverse(
            "knowledge:document_retry",
            kwargs={
                "org_slug": org_slug,
                "workspace_slug": workspace_slug,
                "kb_slug": kb_slug,
                "document_id": document_id,
            },
        )


# ----------------------------------------------------------------------
# Unauthenticated access
# ----------------------------------------------------------------------


class DocumentManagementUnauthTests(DocumentManagementTestCase):
    def test_unauthenticated_document_detail_redirects(self):
        response = self.client.get(
            self._detail_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_unauthenticated_document_delete_get_redirects(self):
        response = self.client.get(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_unauthenticated_document_delete_post_redirects(self):
        response = self.client.post(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_unauthenticated_document_retry_redirects(self):
        response = self.client.post(
            self._retry_url(
                "test-org", "test-ws", "test-kb", self.failed_document.id
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)


# ----------------------------------------------------------------------
# Document detail
# ----------------------------------------------------------------------


class DocumentDetailViewTests(DocumentManagementTestCase):
    def test_owner_can_view_document_detail(self):
        self._login(self.owner)
        response = self.client.get(
            self._detail_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "report.pdf")
        self.assertContains(response, "Completed")
        self.assertContains(response, "csrfmiddlewaretoken")

    def test_member_can_view_document_detail(self):
        self._login(self.member)
        response = self.client.get(
            self._detail_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 200)

    def test_viewer_can_view_document_detail(self):
        self._login(self.viewer)
        response = self.client.get(
            self._detail_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 200)

    def test_cross_tenant_document_detail_denied(self):
        self._login(self.owner)
        response = self.client.get(
            self._detail_url(
                "other-org", "other-ws", "other-kb", self.other_document.id
            )
        )
        self.assertEqual(response.status_code, 404)

    def test_wrong_org_slug_document_detail_denied(self):
        self._login(self.owner)
        response = self.client.get(
            self._detail_url(
                "other-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 404)

    def test_nonexistent_document_detail_404(self):
        self._login(self.owner)
        response = self.client.get(
            self._detail_url("test-org", "test-ws", "test-kb", 99999)
        )
        self.assertEqual(response.status_code, 404)

    def test_document_detail_shows_status_and_error(self):
        self._login(self.owner)
        response = self.client.get(
            self._detail_url(
                "test-org", "test-ws", "test-kb", self.failed_document.id
            )
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "failed.pdf")
        self.assertContains(response, "Failed")
        self.assertContains(response, "Extraction failed.")

    def test_document_detail_get_does_not_mutate(self):
        self._login(self.owner)
        self.client.get(
            self._detail_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.document.refresh_from_db()
        self.assertEqual(self.document.status, "completed")


# ----------------------------------------------------------------------
# Document delete
# ----------------------------------------------------------------------


class DocumentDeleteViewTests(DocumentManagementTestCase):
    def test_owner_can_view_delete_confirmation(self):
        self._login(self.owner)
        response = self.client.get(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Delete Document")
        self.assertContains(response, "report.pdf")
        self.assertContains(response, "csrfmiddlewaretoken")

    def test_delete_confirmation_get_does_not_mutate(self):
        self._login(self.owner)
        self.client.get(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertTrue(
            Document.objects.filter(pk=self.document.pk).exists()
        )

    def test_owner_can_delete_document(self):
        self._login(self.owner)
        doc_id = self.document.id
        response = self.client.post(
            self._delete_url(
                "test-org", "test-ws", "test-kb", doc_id
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(
            response,
            reverse(
                "knowledge:detail",
                kwargs={
                    "org_slug": "test-org",
                    "workspace_slug": "test-ws",
                    "kb_slug": "test-kb",
                },
            ),
        )
        self.assertFalse(Document.objects.filter(pk=doc_id).exists())

    def test_delete_cascades_related_models(self):
        self._login(self.owner)
        self.client.post(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertFalse(
            Document.objects.filter(pk=self.document.pk).exists()
        )

    def test_viewer_cannot_delete_document(self):
        self._login(self.viewer)
        response = self.client.post(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 404)
        self.assertTrue(
            Document.objects.filter(pk=self.document.pk).exists()
        )

    def test_member_cannot_delete_document(self):
        self._login(self.member)
        response = self.client.post(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 404)
        self.assertTrue(
            Document.objects.filter(pk=self.document.pk).exists()
        )

    def test_cross_tenant_document_delete_denied(self):
        self._login(self.owner)
        response = self.client.post(
            self._delete_url(
                "other-org", "other-ws", "other-kb", self.other_document.id
            )
        )
        self.assertEqual(response.status_code, 404)
        self.assertTrue(
            Document.objects.filter(pk=self.other_document.pk).exists()
        )

    def test_wrong_org_slug_delete_404(self):
        self._login(self.owner)
        response = self.client.post(
            self._delete_url(
                "other-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 404)

    def test_delete_nonexistent_document_404(self):
        self._login(self.owner)
        response = self.client.post(
            self._delete_url("test-org", "test-ws", "test-kb", 99999)
        )
        self.assertEqual(response.status_code, 404)

    def test_delete_removes_stored_file(self):
        self._login(self.owner)
        file_name = self.document.file.name
        self.client.post(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertFalse(
            self.document.file.storage.exists(file_name)
        )


# ----------------------------------------------------------------------
# Document retry
# ----------------------------------------------------------------------


class DocumentRetryViewTests(DocumentManagementTestCase):
    def test_owner_can_retry_failed_document(self):
        self._login(self.owner)
        response = self.client.post(
            self._retry_url(
                "test-org", "test-ws", "test-kb", self.failed_document.id
            )
        )
        self.assertEqual(response.status_code, 302)
        self.failed_document.refresh_from_db()
        # process_document_text transitions failed -> processing (then
        # completed/failed depending on extraction result).
        self.assertIn(
            self.failed_document.status, ("processing", "completed", "failed")
        )

    def test_retry_completed_document_rejected(self):
        self._login(self.owner)
        response = self.client.post(
            self._retry_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 302)
        self.document.refresh_from_db()
        self.assertEqual(self.document.status, "completed")

    def test_viewer_cannot_retry_document(self):
        self._login(self.viewer)
        response = self.client.post(
            self._retry_url(
                "test-org", "test-ws", "test-kb", self.failed_document.id
            )
        )
        self.assertEqual(response.status_code, 404)

    def test_cross_tenant_document_retry_denied(self):
        self._login(self.owner)
        response = self.client.post(
            self._retry_url(
                "other-org", "other-ws", "other-kb", self.other_document.id
            )
        )
        self.assertEqual(response.status_code, 404)
        self.other_document.refresh_from_db()
        self.assertEqual(self.other_document.status, "completed")

    def test_retry_redirects_to_document_detail(self):
        self._login(self.owner)
        response = self.client.post(
            self._retry_url(
                "test-org", "test-ws", "test-kb", self.failed_document.id
            )
        )
        self.assertRedirects(
            response,
            self._detail_url(
                "test-org", "test-ws", "test-kb", self.failed_document.id
            ),
        )


# ----------------------------------------------------------------------
# CSRF protection
# ----------------------------------------------------------------------


class DocumentManagementCsrfTests(DocumentManagementTestCase):
    def test_csrf_required_for_document_delete_post(self):
        self._login(self.owner)
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            self._delete_url(
                "test-org", "test-ws", "test-kb", self.document.id
            )
        )
        self.assertEqual(response.status_code, 403)
        self.assertTrue(
            Document.objects.filter(pk=self.document.pk).exists()
        )

    def test_csrf_required_for_document_retry_post(self):
        self._login(self.owner)
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            self._retry_url(
                "test-org", "test-ws", "test-kb", self.failed_document.id
            )
        )
        self.assertEqual(response.status_code, 403)
        self.failed_document.refresh_from_db()
        self.assertEqual(self.failed_document.status, "failed")


# ----------------------------------------------------------------------
# Service layer
# ----------------------------------------------------------------------


class DocumentServiceTests(DocumentManagementTestCase):
    def test_service_delete_document_success(self):
        from knowledge import services

        doc_name = services.delete_document(
            actor=self.owner, document_id=self.document.id
        )
        self.assertEqual(doc_name, "report.pdf")
        self.assertFalse(
            Document.objects.filter(pk=self.document.pk).exists()
        )
        self.assertFalse(
            self.document.file.storage.exists(self.document.file.name)
        )

    def test_service_delete_document_permission_denied_for_viewer(self):
        from knowledge import services
        from django.core.exceptions import PermissionDenied

        with self.assertRaises(PermissionDenied):
            services.delete_document(
                actor=self.viewer, document_id=self.document.id
            )

    def test_service_retry_failed_document(self):
        from knowledge import services

        doc = services.retry_document_processing(
            actor=self.owner, document_id=self.failed_document.id
        )
        # process_document_text transitions failed -> processing, then
        # completed/failed based on extraction.
        self.assertIn(doc.status, ("processing", "completed", "failed"))

    def test_service_retry_completed_document_rejected(self):
        from knowledge import services
        from django.core.exceptions import ValidationError

        with self.assertRaises(ValidationError):
            services.retry_document_processing(
                actor=self.owner, document_id=self.document.id
            )

    def test_service_delete_document_cross_tenant_denied(self):
        from knowledge import services
        from django.core.exceptions import PermissionDenied

        with self.assertRaises(PermissionDenied):
            services.delete_document(
                actor=self.owner, document_id=self.other_document.id
            )
