"""
Focused tests for Knowledge Base update/delete management (Phase 3 Step 1).

Covers:
- Update a KnowledgeBase (name, slug, description).
- Delete a KnowledgeBase and cascade-delete its documents.
- Workspace and organization tenant isolation.
- Cross-tenant access denial.
- Unauthorized users (viewer, non-member).
- CSRF protection for mutations.
- GET requests remain read-only (no mutation).
- Existing relationships (documents) respected on deletion.
"""

from django.test import TestCase, Client
from django.urls import reverse
from django.contrib.auth import get_user_model

from organizations.models import Organization, Workspace, OrganizationMembership, WorkspaceMembership
from knowledge.models import KnowledgeBase, Document
from knowledge import services

User = get_user_model()


class KnowledgeBaseManagementTestCase(TestCase):
    """Fixtures and helpers for KB update/delete tests."""

    def setUp(self):
        self.owner = User.objects.create_user(
            email="owner@example.com", password="password123",
            is_active=True, is_verified=True,
        )
        self.member = User.objects.create_user(
            email="member@example.com", password="password123",
            is_active=True, is_verified=True,
        )
        self.viewer = User.objects.create_user(
            email="viewer@example.com", password="password123",
            is_active=True, is_verified=True,
        )
        self.other_owner = User.objects.create_user(
            email="other@example.com", password="password123",
            is_active=True, is_verified=True,
        )

        self.org = Organization.objects.create(
            owner=self.owner, name="Test Org", slug="test-org", is_active=True,
        )
        self.other_org = Organization.objects.create(
            owner=self.other_owner, name="Other Org", slug="other-org", is_active=True,
        )

        OrganizationMembership.objects.create(
            organization=self.org, user=self.member, role="member", is_active=True,
        )
        OrganizationMembership.objects.create(
            organization=self.org, user=self.viewer, role="viewer", is_active=True,
        )

        self.workspace = Workspace.objects.create(
            organization=self.org, created_by=self.owner,
            name="Test Workspace", slug="test-ws", is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.workspace, user=self.owner, role="admin", is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.workspace, user=self.member, role="member", is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.workspace, user=self.viewer, role="viewer", is_active=True,
        )

        self.kb = KnowledgeBase.objects.create(
            workspace=self.workspace, created_by=self.owner,
            name="Original KB", slug="original-kb", description="Original desc.",
            is_active=True,
        )
        self.document = Document.objects.create(
            knowledge_base=self.kb,
            original_filename="doc1.pdf",
            file="knowledge_base_docs/doc1.pdf",
            file_size=100,
            content_type="application/pdf",
            uploaded_by=self.owner,
        )

        self.other_workspace = Workspace.objects.create(
            organization=self.other_org, created_by=self.other_owner,
            name="Other Workspace", slug="other-ws", is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.other_workspace, user=self.other_owner,
            role="admin", is_active=True,
        )
        self.other_kb = KnowledgeBase.objects.create(
            workspace=self.other_workspace, created_by=self.other_owner,
            name="Other KB", slug="other-kb", is_active=True,
        )

    def _login(self, user):
        self.client.login(email=user.email, password="password123")

    def _update_url(self, org_slug, workspace_slug, kb_slug):
        return reverse(
            "knowledge:update",
            kwargs={"org_slug": org_slug, "workspace_slug": workspace_slug, "kb_slug": kb_slug},
        )

    def _delete_url(self, org_slug, workspace_slug, kb_slug):
        return reverse(
            "knowledge:delete",
            kwargs={"org_slug": org_slug, "workspace_slug": workspace_slug, "kb_slug": kb_slug},
        )


# ----------------------------------------------------------------------
# Unauthenticated access
# ----------------------------------------------------------------------


class KnowledgeBaseManagementUnauthTests(KnowledgeBaseManagementTestCase):
    def test_unauthenticated_get_update_redirects_to_login(self):
        response = self.client.get(
            self._update_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_unauthenticated_post_update_redirects_to_login(self):
        response = self.client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={"name": "X", "slug": "x", "description": ""},
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_unauthenticated_get_delete_redirects_to_login(self):
        response = self.client.get(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_unauthenticated_post_delete_redirects_to_login(self):
        response = self.client.post(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)


# ----------------------------------------------------------------------
# Update view
# ----------------------------------------------------------------------


class KnowledgeBaseUpdateViewTests(KnowledgeBaseManagementTestCase):
    def test_owner_can_view_update_page(self):
        self._login(self.owner)
        response = self.client.get(
            self._update_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Edit Knowledge Base")
        self.assertContains(response, "csrfmiddlewaretoken")
        self.assertContains(response, "Original KB")
        self.assertContains(response, "original-kb")
        self.assertContains(response, "Original desc.")

    def test_owner_can_update_knowledge_base(self):
        self._login(self.owner)
        before = KnowledgeBase.objects.count()
        response = self.client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={
                "name": "Renamed KB",
                "slug": "renamed-kb",
                "description": "Updated description.",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(KnowledgeBase.objects.count(), before)
        kb = KnowledgeBase.objects.get(pk=self.kb.pk)
        self.assertEqual(kb.name, "Renamed KB")
        self.assertEqual(kb.slug, "renamed-kb")
        self.assertEqual(kb.description, "Updated description.")
        self.assertEqual(kb.created_by, self.owner)  # unchanged

    def test_update_redirects_to_detail_with_new_slug(self):
        self._login(self.owner)
        response = self.client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={"name": "Renamed KB", "slug": "renamed-kb", "description": ""},
        )
        self.assertRedirects(
            response,
            reverse(
                "knowledge:detail",
                kwargs={
                    "org_slug": "test-org",
                    "workspace_slug": "test-ws",
                    "kb_slug": "renamed-kb",
                },
            ),
        )

    def test_viewer_cannot_update(self):
        self._login(self.viewer)
        response = self.client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={"name": "X", "slug": "x", "description": ""},
        )
        self.assertEqual(response.status_code, 404)
        self.kb.refresh_from_db()
        self.assertEqual(self.kb.name, "Original KB")

    def test_member_cannot_update(self):
        self._login(self.member)
        response = self.client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={"name": "X", "slug": "x", "description": ""},
        )
        self.assertEqual(response.status_code, 404)

    def test_cross_tenant_update_denied(self):
        self._login(self.owner)
        response = self.client.post(
            self._update_url("other-org", "other-ws", "other-kb"),
            data={"name": "X", "slug": "x", "description": ""},
        )
        self.assertEqual(response.status_code, 404)
        self.other_kb.refresh_from_db()
        self.assertEqual(self.other_kb.name, "Other KB")

    def test_wrong_org_slug_returns_404(self):
        self._login(self.owner)
        response = self.client.get(
            self._update_url("other-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 404)

    def test_inactive_workspace_returns_404(self):
        self._login(self.owner)
        Workspace.objects.filter(pk=self.workspace.pk).update(is_active=False)
        response = self.client.get(
            self._update_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 404)

    def test_inactive_organization_returns_404(self):
        self._login(self.owner)
        Organization.objects.filter(pk=self.org.pk).update(is_active=False)
        response = self.client.get(
            self._update_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 404)

    def test_update_duplicate_slug_rejected(self):
        self._login(self.owner)
        KnowledgeBase.objects.create(
            workspace=self.workspace, created_by=self.owner,
            name="Other KB", slug="other-kb-slug", is_active=True,
        )
        before = KnowledgeBase.objects.get(pk=self.kb.pk).name
        response = self.client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={"name": "X", "slug": "other-kb-slug", "description": ""},
        )
        self.assertEqual(response.status_code, 302)
        self.kb.refresh_from_db()
        self.assertEqual(self.kb.name, before)
        self.assertEqual(self.kb.slug, "original-kb")

    def test_update_empty_name_rejected(self):
        self._login(self.owner)
        response = self.client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={"name": "", "slug": "original-kb", "description": ""},
        )
        self.assertEqual(response.status_code, 200)  # re-renders form with error
        self.kb.refresh_from_db()
        self.assertEqual(self.kb.name, "Original KB")

    def test_update_get_does_not_mutate(self):
        self._login(self.owner)
        self.client.get(
            self._update_url("test-org", "test-ws", "original-kb")
        )
        self.kb.refresh_from_db()
        self.assertEqual(self.kb.name, "Original KB")
        self.assertEqual(self.kb.slug, "original-kb")


# ----------------------------------------------------------------------
# Delete view
# ----------------------------------------------------------------------


class KnowledgeBaseDeleteViewTests(KnowledgeBaseManagementTestCase):
    def test_owner_can_view_delete_confirmation(self):
        self._login(self.owner)
        response = self.client.get(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Delete Knowledge Base")
        self.assertContains(response, "Original KB")
        self.assertContains(response, "csrfmiddlewaretoken")

    def test_owner_can_delete_knowledge_base(self):
        self._login(self.owner)
        doc_count_before = Document.objects.filter(knowledge_base=self.kb).count()
        self.assertGreater(doc_count_before, 0)

        response = self.client.post(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(
            response,
            reverse(
                "knowledge:list",
                kwargs={"org_slug": "test-org", "workspace_slug": "test-ws"},
            ),
        )
        # KB deleted
        self.assertFalse(
            KnowledgeBase.objects.filter(pk=self.kb.pk).exists()
        )
        # Documents cascade-deleted
        self.assertEqual(
            Document.objects.filter(knowledge_base=self.kb).count(), 0
        )

    def test_viewer_cannot_delete(self):
        self._login(self.viewer)
        response = self.client.post(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 404)
        self.assertTrue(
            KnowledgeBase.objects.filter(pk=self.kb.pk).exists()
        )

    def test_member_cannot_delete(self):
        self._login(self.member)
        response = self.client.post(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 404)
        self.assertTrue(
            KnowledgeBase.objects.filter(pk=self.kb.pk).exists()
        )

    def test_cross_tenant_delete_denied(self):
        self._login(self.owner)
        response = self.client.post(
            self._delete_url("other-org", "other-ws", "other-kb")
        )
        self.assertEqual(response.status_code, 404)
        self.assertTrue(
            KnowledgeBase.objects.filter(pk=self.other_kb.pk).exists()
        )

    def test_wrong_org_slug_delete_returns_404(self):
        self._login(self.owner)
        response = self.client.post(
            self._delete_url("other-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 404)

    def test_inactive_workspace_delete_returns_404(self):
        self._login(self.owner)
        Workspace.objects.filter(pk=self.workspace.pk).update(is_active=False)
        response = self.client.post(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 404)

    def test_get_delete_does_not_mutate(self):
        self._login(self.owner)
        self.client.get(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertTrue(
            KnowledgeBase.objects.filter(pk=self.kb.pk).exists()
        )
        self.assertEqual(
            Document.objects.filter(knowledge_base=self.kb).count(), 1
        )

    def test_delete_nonexistent_kb_returns_404(self):
        self._login(self.owner)
        response = self.client.post(
            self._delete_url("test-org", "test-ws", "does-not-exist")
        )
        self.assertEqual(response.status_code, 404)


# ----------------------------------------------------------------------
# CSRF protection
# ----------------------------------------------------------------------


class KnowledgeBaseManagementCsrfTests(KnowledgeBaseManagementTestCase):
    def test_csrf_required_for_update_post(self):
        self._login(self.owner)
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        before = KnowledgeBase.objects.get(pk=self.kb.pk).name
        response = csrf_client.post(
            self._update_url("test-org", "test-ws", "original-kb"),
            data={"name": "X", "slug": "x", "description": ""},
        )
        self.assertEqual(response.status_code, 403)
        self.kb.refresh_from_db()
        self.assertEqual(self.kb.name, before)

    def test_csrf_required_for_delete_post(self):
        self._login(self.owner)
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            self._delete_url("test-org", "test-ws", "original-kb")
        )
        self.assertEqual(response.status_code, 403)
        self.assertTrue(
            KnowledgeBase.objects.filter(pk=self.kb.pk).exists()
        )


# ----------------------------------------------------------------------
# Service layer
# ----------------------------------------------------------------------


class KnowledgeBaseServiceTests(KnowledgeBaseManagementTestCase):
    def test_service_update_knowledge_base_success(self):
        kb = services.update_knowledge_base(
            actor=self.owner,
            workspace=self.workspace,
            kb_slug="original-kb",
            data={"name": "Svc KB", "slug": "svc-kb", "description": "Svc desc."},
        )
        self.assertEqual(kb.name, "Svc KB")
        self.assertEqual(kb.slug, "svc-kb")
        self.assertEqual(kb.description, "Svc desc.")

    def test_service_update_duplicate_slug_rejected(self):
        KnowledgeBase.objects.create(
            workspace=self.workspace, created_by=self.owner,
            name="Dup", slug="dup-kb", is_active=True,
        )
        with self.assertRaises(Exception):
            services.update_knowledge_base(
                actor=self.owner,
                workspace=self.workspace,
                kb_slug="original-kb",
                data={"name": "X", "slug": "dup-kb", "description": ""},
            )

    def test_service_update_empty_name_rejected(self):
        with self.assertRaises(Exception):
            services.update_knowledge_base(
                actor=self.owner,
                workspace=self.workspace,
                kb_slug="original-kb",
                data={"name": "", "slug": "original-kb", "description": ""},
            )

    def test_service_delete_knowledge_base_cascades_documents(self):
        services.delete_knowledge_base(
            actor=self.owner,
            workspace=self.workspace,
            kb_slug="original-kb",
        )
        self.assertFalse(
            KnowledgeBase.objects.filter(pk=self.kb.pk).exists()
        )
        self.assertEqual(
            Document.objects.filter(knowledge_base=self.kb).count(), 0
        )

    def test_service_delete_permission_denied_for_viewer(self):
        with self.assertRaises(Exception):
            services.delete_knowledge_base(
                actor=self.viewer,
                workspace=self.workspace,
                kb_slug="original-kb",
            )
