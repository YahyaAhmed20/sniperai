"""
Tests for Organization and Workspace management views.

Covers:
  - Permissions (owner vs member vs viewer vs unaffiliated user)
  - Tenant isolation (cross-tenant access denied)
  - Workspace creation, update, selection
  - Organization update
  - Membership views
  - Organization membership management (add, role change, activate/deactivate)
  - Workspace membership management (add, role change, activate/deactivate)
  - Workspace Admin permissions
  - Owner protection
  - CSRF protection
"""

from django.test import TestCase, Client
from django.urls import reverse
from django.utils import timezone

from accounts.models import User
from organizations.models import (
    Organization,
    Workspace,
    OrganizationMembership,
    WorkspaceMembership,
)


class BaseOrgTestCase(TestCase):
    """Helper to create users, organizations, workspaces, and memberships."""

    def setUp(self):
        self.client = Client()

        # Owner user
        self.owner = User.objects.create_user(
            email="owner@example.com",
            password="TestPass123!",
        )
        self.owner.is_active = True
        self.owner.is_verified = True
        self.owner.save()

        # Member user
        self.member = User.objects.create_user(
            email="member@example.com",
            password="TestPass123!",
        )
        self.member.is_active = True
        self.member.is_verified = True
        self.member.save()

        # Viewer user
        self.viewer = User.objects.create_user(
            email="viewer@example.com",
            password="TestPass123!",
        )
        self.viewer.is_active = True
        self.viewer.is_verified = True
        self.viewer.save()

        # Unaffiliated user (no org membership)
        self.outsider = User.objects.create_user(
            email="outsider@example.com",
            password="TestPass123!",
        )
        self.outsider.is_active = True
        self.outsider.is_verified = True
        self.outsider.save()

        # Organization owned by self.owner
        self.org = Organization.objects.create(
            owner=self.owner,
            name="Test Org",
            slug="test-org",
        )

        # Workspace in the org
        self.ws = Workspace.objects.create(
            organization=self.org,
            created_by=self.owner,
            name="Test Workspace",
            slug="test-ws",
        )

        # Owner has WorkspaceMembership admin
        WorkspaceMembership.objects.create(
            workspace=self.ws,
            user=self.owner,
            role="admin",
            is_active=True,
        )

        # Member has org membership + workspace membership
        OrganizationMembership.objects.create(
            organization=self.org,
            user=self.member,
            role="member",
            is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws,
            user=self.member,
            role="member",
            is_active=True,
        )

        # Viewer has org membership + workspace membership
        OrganizationMembership.objects.create(
            organization=self.org,
            user=self.viewer,
            role="viewer",
            is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws,
            user=self.viewer,
            role="viewer",
            is_active=True,
        )

        # Another org for isolation tests
        self.other_org = Organization.objects.create(
            owner=self.outsider,
            name="Other Org",
            slug="other-org",
        )
        self.other_ws = Workspace.objects.create(
            organization=self.other_org,
            created_by=self.outsider,
            name="Other Workspace",
            slug="other-ws",
        )
        WorkspaceMembership.objects.create(
            workspace=self.other_ws,
            user=self.outsider,
            role="admin",
            is_active=True,
        )


class OrganizationDetailViewTests(BaseOrgTestCase):
    """Tests for the organization detail view."""

    def test_owner_can_view_organization(self):
        self.client.force_login(self.owner)
        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.org.name)

    def test_member_can_view_organization(self):
        self.client.force_login(self.member)
        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 200)

    def test_viewer_can_view_organization(self):
        self.client.force_login(self.viewer)
        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 200)

    def test_outsider_cannot_view_organization(self):
        self.client.force_login(self.outsider)
        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 403)

    def test_organization_shows_workspaces(self):
        self.client.force_login(self.owner)
        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertContains(response, self.ws.name)


class OrganizationUpdateViewTests(BaseOrgTestCase):
    """Tests for updating an organization."""

    def test_owner_can_update_organization(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse("organizations:org_update", kwargs={"org_slug": self.org.slug}),
            {
                "name": "Updated Org",
                "slug": "updated-org",
                "is_active": "on",
            },
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_detail", kwargs={"org_slug": "updated-org"}),
        )
        self.org.refresh_from_db()
        self.assertEqual(self.org.name, "Updated Org")

    def test_member_cannot_update_organization(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse("organizations:org_update", kwargs={"org_slug": self.org.slug}),
            {
                "name": "Hacked Org",
                "slug": "hacked-org",
                "is_active": "on",
            },
        )
        self.assertEqual(response.status_code, 403)

    def test_outsider_cannot_update_organization(self):
        self.client.force_login(self.outsider)
        response = self.client.post(
            reverse("organizations:org_update", kwargs={"org_slug": self.org.slug}),
            {
                "name": "Hacked Org",
                "slug": "hacked-org",
                "is_active": "on",
            },
        )
        self.assertEqual(response.status_code, 403)


class WorkspaceCreateViewTests(BaseOrgTestCase):
    """Tests for creating a workspace."""

    def test_owner_can_create_workspace(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse("organizations:workspace_create", kwargs={"org_slug": self.org.slug}),
            {
                "name": "New Workspace",
                "slug": "new-ws",
            },
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug}),
        )
        self.assertTrue(
            Workspace.objects.filter(
                organization=self.org, slug="new-ws"
            ).exists()
        )

    def test_member_cannot_create_workspace(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse("organizations:workspace_create", kwargs={"org_slug": self.org.slug}),
            {
                "name": "Hacked WS",
                "slug": "hacked-ws",
            },
        )
        self.assertEqual(response.status_code, 403)
        self.assertFalse(
            Workspace.objects.filter(
                organization=self.org, slug="hacked-ws"
            ).exists()
        )


class WorkspaceUpdateViewTests(BaseOrgTestCase):
    """Tests for updating a workspace."""

    def test_owner_can_update_workspace(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_update",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {
                "name": "Updated Workspace",
                "slug": "updated-ws",
                "is_active": "on",
            },
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug}),
        )
        self.ws.refresh_from_db()
        self.assertEqual(self.ws.name, "Updated Workspace")

    def test_member_cannot_update_workspace(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_update",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {
                "name": "Hacked WS",
                "slug": "hacked-ws",
                "is_active": "on",
            },
        )
        self.assertEqual(response.status_code, 403)


class WorkspaceSelectViewTests(BaseOrgTestCase):
    """Tests for selecting an active workspace."""

    def test_owner_can_select_workspace(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_select",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertRedirects(response, reverse("core:dashboard"))
        self.assertEqual(
            self.client.session.get("active_workspace_id"), self.ws.id
        )
        self.assertEqual(
            self.client.session.get("active_workspace_slug"), self.ws.slug
        )

    def test_select_workspace_get_rejected(self):
        self.client.force_login(self.owner)
        response = self.client.get(
            reverse(
                "organizations:workspace_select",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 405)

    def test_outsider_cannot_select_workspace(self):
        self.client.force_login(self.outsider)
        response = self.client.post(
            reverse(
                "organizations:workspace_select",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)
        self.assertIsNone(
            self.client.session.get("active_workspace_id")
        )

    def test_inactive_workspace_cannot_be_selected(self):
        self.client.force_login(self.owner)
        self.ws.is_active = False
        self.ws.save()
        response = self.client.post(
            reverse(
                "organizations:workspace_select",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)
        self.assertIsNone(
            self.client.session.get("active_workspace_id")
        )

    def test_select_workspace_csrf_required(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_select",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)

    def test_select_workspace_csrf_valid(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        csrf_client.get(
            reverse(
                "organizations:org_detail",
                kwargs={"org_slug": self.org.slug},
            )
        )
        csrf_token = csrf_client.cookies.get("csrftoken")
        self.assertIsNotNone(csrf_token)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_select",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"csrfmiddlewaretoken": csrf_token.value},
        )
        self.assertRedirects(response, reverse("core:dashboard"))
        self.assertEqual(
            csrf_client.session.get("active_workspace_id"), self.ws.id
        )


class OrganizationMembershipsViewTests(BaseOrgTestCase):
    """Tests for the organization memberships view."""

    def test_owner_can_view_memberships(self):
        self.client.force_login(self.owner)
        response = self.client.get(
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.member.email)

    def test_member_cannot_view_memberships(self):
        self.client.force_login(self.member)
        response = self.client.get(
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 403)

    def test_normal_user_sees_only_owned_workspaces_in_same_org(self):
        hidden_ws = Workspace.objects.create(
            organization=self.org,
            created_by=self.owner,
            name="Hidden Workspace",
            slug="hidden-ws",
        )

        self.client.force_login(self.member)
        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "Hidden Workspace")
        self.assertContains(response, self.ws.name)


class TenantIsolationTests(BaseOrgTestCase):
    """Tests that users cannot access other tenants' resources."""

    def test_outsider_cannot_access_other_org(self):
        self.client.force_login(self.outsider)
        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 403)

    def test_owner_cannot_access_other_org(self):
        self.client.force_login(self.owner)
        response = self.client.get(
            reverse(
                "organizations:org_detail",
                kwargs={"org_slug": self.other_org.slug},
            )
        )
        self.assertEqual(response.status_code, 403)

    def test_member_cannot_access_other_org_workspace(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_select",
                kwargs={
                    "org_slug": self.other_org.slug,
                    "workspace_slug": self.other_ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)


class WorkspaceReactivateTests(BaseOrgTestCase):
    """Tests for reactivating inactive workspaces."""

    def test_admin_can_reactivate_inactive_workspace(self):
        self.client.force_login(self.owner)
        self.ws.is_active = False
        self.ws.save()

        response = self.client.post(
            reverse(
                "organizations:workspace_reactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug}),
        )
        self.ws.refresh_from_db()
        self.assertTrue(self.ws.is_active)

    def test_member_cannot_reactivate_workspace(self):
        self.client.force_login(self.member)
        self.ws.is_active = False
        self.ws.save()

        response = self.client.post(
            reverse(
                "organizations:workspace_reactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)
        self.ws.refresh_from_db()
        self.assertFalse(self.ws.is_active)

    def test_outsider_cannot_reactivate_workspace(self):
        self.client.force_login(self.outsider)
        response = self.client.post(
            reverse(
                "organizations:workspace_reactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)

    def test_reactivate_workspace_csrf_required(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        self.ws.is_active = False
        self.ws.save()
        response = csrf_client.post(
            reverse(
                "organizations:workspace_reactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)

    def test_admin_sees_inactive_workspaces(self):
        self.client.force_login(self.owner)
        self.ws.is_active = False
        self.ws.save()

        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.ws.name)
        self.assertContains(response, "Inactive")

    def test_normal_user_sees_only_active_workspaces(self):
        self.client.force_login(self.member)
        self.ws.is_active = False
        self.ws.save()

        response = self.client.get(
            reverse("organizations:org_detail", kwargs={"org_slug": self.org.slug})
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, self.ws.name)

    def test_admin_cannot_access_other_org_inactive_workspace(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_reactivate",
                kwargs={
                    "org_slug": self.other_org.slug,
                    "workspace_slug": self.other_ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)


class OrganizationMembershipManagementTests(BaseOrgTestCase):
    """Tests for organization membership management (add, role change, activate/deactivate)."""

    def test_owner_can_add_organization_member(self):
        new_user = User.objects.create_user(
            email="newmember@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_add",
                kwargs={"org_slug": self.org.slug},
            ),
            {"email": "newmember@example.com", "role": "member"},
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug}),
        )
        self.assertTrue(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, is_active=True
            ).exists()
        )

    def test_admin_can_add_organization_member(self):
        org_mem = OrganizationMembership.objects.get(
            organization=self.org, user=self.member
        )
        org_mem.role = "admin"
        org_mem.save()

        new_user = User.objects.create_user(
            email="newmember2@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:org_membership_add",
                kwargs={"org_slug": self.org.slug},
            ),
            {"email": "newmember2@example.com", "role": "viewer"},
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug}),
        )
        self.assertTrue(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, role="viewer", is_active=True
            ).exists()
        )

    def test_viewer_cannot_add_organization_member(self):
        self.client.force_login(self.viewer)
        response = self.client.post(
            reverse(
                "organizations:org_membership_add",
                kwargs={"org_slug": self.org.slug},
            ),
            {"email": "newmember@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_outsider_cannot_add_organization_member(self):
        self.client.force_login(self.outsider)
        response = self.client.post(
            reverse(
                "organizations:org_membership_add",
                kwargs={"org_slug": self.org.slug},
            ),
            {"email": "newmember@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_add_duplicate_organization_member_rejected(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_add",
                kwargs={"org_slug": self.org.slug},
            ),
            {"email": self.member.email, "role": "admin"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            OrganizationMembership.objects.filter(
                organization=self.org, user=self.member
            ).count(),
            1,
        )

    def test_add_nonexistent_user_rejected(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_add",
                kwargs={"org_slug": self.org.slug},
            ),
            {"email": "nonexistent@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            OrganizationMembership.objects.filter(
                organization=self.org, user__email="nonexistent@example.com"
            ).count(),
            0,
        )

    def test_owner_can_change_member_role(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_role",
                kwargs={"org_slug": self.org.slug, "user_id": self.member.id},
            ),
            {"role": "admin"},
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug}),
        )
        org_mem = OrganizationMembership.objects.get(
            organization=self.org, user=self.member
        )
        self.assertEqual(org_mem.role, "admin")

    def test_owner_cannot_change_owner_role(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_role",
                kwargs={"org_slug": self.org.slug, "user_id": self.owner.id},
            ),
            {"role": "viewer"},
        )
        self.assertEqual(response.status_code, 302)
        self.org.refresh_from_db()
        self.assertEqual(self.org.owner, self.owner)

    def test_member_can_change_viewer_role(self):
        org_mem = OrganizationMembership.objects.get(
            organization=self.org, user=self.member
        )
        org_mem.role = "admin"
        org_mem.save()

        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:org_membership_role",
                kwargs={"org_slug": self.org.slug, "user_id": self.viewer.id},
            ),
            {"role": "member"},
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug}),
        )
        org_mem = OrganizationMembership.objects.get(
            organization=self.org, user=self.viewer
        )
        self.assertEqual(org_mem.role, "member")

    def test_owner_can_deactivate_member(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_deactivate",
                kwargs={"org_slug": self.org.slug, "user_id": self.member.id},
            )
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug}),
        )
        org_mem = OrganizationMembership.objects.get(
            organization=self.org, user=self.member
        )
        self.assertFalse(org_mem.is_active)

    def test_owner_can_reactivate_member(self):
        org_mem = OrganizationMembership.objects.get(
            organization=self.org, user=self.member
        )
        org_mem.is_active = False
        org_mem.save()

        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_reactivate",
                kwargs={"org_slug": self.org.slug, "user_id": self.member.id},
            )
        )
        self.assertRedirects(
            response,
            reverse("organizations:org_memberships", kwargs={"org_slug": self.org.slug}),
        )
        org_mem.refresh_from_db()
        self.assertTrue(org_mem.is_active)

    def test_owner_cannot_deactivate_self(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_deactivate",
                kwargs={"org_slug": self.org.slug, "user_id": self.owner.id},
            )
        )
        self.assertEqual(response.status_code, 302)
        self.owner.refresh_from_db()
        self.assertTrue(self.owner.is_active)

    def test_csrf_required_for_org_membership_add(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            reverse(
                "organizations:org_membership_add",
                kwargs={"org_slug": self.org.slug},
            ),
            {"email": "newmember@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_csrf_required_for_org_membership_role(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            reverse(
                "organizations:org_membership_role",
                kwargs={"org_slug": self.org.slug, "user_id": self.member.id},
            ),
            {"role": "admin"},
        )
        self.assertEqual(response.status_code, 403)


class WorkspaceMembershipManagementTests(BaseOrgTestCase):
    """Tests for workspace membership management."""

    def test_owner_can_add_workspace_member(self):
        new_user = User.objects.create_user(
            email="wsnew@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()
        OrganizationMembership.objects.create(
            organization=self.org,
            user=new_user,
            role="member",
            is_active=True,
        )

        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "wsnew@example.com", "role": "member"},
        )
        self.assertRedirects(
            response,
            reverse(
                "organizations:workspace_memberships",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
        )
        self.assertTrue(
            WorkspaceMembership.objects.filter(
                workspace=self.ws, user=new_user, is_active=True
            ).exists()
        )

    def test_member_cannot_add_workspace_member(self):
        new_user = User.objects.create_user(
            email="wsnew2@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()
        OrganizationMembership.objects.create(
            organization=self.org,
            user=new_user,
            role="member",
            is_active=True,
        )

        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "wsnew2@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_outsider_cannot_add_workspace_member(self):
        self.client.force_login(self.outsider)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "newmember@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_add_user_without_org_membership_rejected(self):
        new_user = User.objects.create_user(
            email="noorg@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "noorg@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(
            WorkspaceMembership.objects.filter(
                workspace=self.ws, user=new_user
            ).exists()
        )

    def test_owner_can_change_workspace_member_role(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_role",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.member.id,
                },
            ),
            {"role": "admin"},
        )
        self.assertRedirects(
            response,
            reverse(
                "organizations:workspace_memberships",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
        )
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.member
        )
        self.assertEqual(ws_mem.role, "admin")

    def test_owner_can_deactivate_workspace_member(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_deactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.member.id,
                },
            )
        )
        self.assertRedirects(
            response,
            reverse(
                "organizations:workspace_memberships",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
        )
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.member
        )
        self.assertFalse(ws_mem.is_active)

    def test_owner_can_reactivate_workspace_member(self):
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.member
        )
        ws_mem.is_active = False
        ws_mem.save()

        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_reactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.member.id,
                },
            )
        )
        self.assertRedirects(
            response,
            reverse(
                "organizations:workspace_memberships",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
        )
        ws_mem.refresh_from_db()
        self.assertTrue(ws_mem.is_active)

    def test_member_cannot_access_other_org_workspace_memberships(self):
        self.client.force_login(self.member)
        response = self.client.get(
            reverse(
                "organizations:workspace_memberships",
                kwargs={
                    "org_slug": self.other_org.slug,
                    "workspace_slug": self.other_ws.slug,
                },
            )
        )
        self.assertEqual(response.status_code, 403)

    def test_csrf_required_for_workspace_membership_add(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "newmember@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_csrf_required_for_workspace_membership_role(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_membership_role",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.member.id,
                },
            ),
            {"role": "admin"},
        )
        self.assertEqual(response.status_code, 403)


class WorkspaceAdminMembershipTests(BaseOrgTestCase):
    def setUp(self):
        super().setUp()
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.member
        )
        ws_mem.role = "admin"
        ws_mem.save()

    def test_ws_admin_can_add_workspace_member(self):
        new_user = User.objects.create_user(
            email="wsadminnew@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()
        OrganizationMembership.objects.create(
            organization=self.org,
            user=new_user,
            role="member",
            is_active=True,
        )

        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "wsadminnew@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertTrue(
            WorkspaceMembership.objects.filter(
                workspace=self.ws, user=new_user, is_active=True
            ).exists()
        )

    def test_ws_admin_can_change_workspace_member_role(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_role",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.viewer.id,
                },
            ),
            {"role": "admin"},
        )
        self.assertEqual(response.status_code, 302)
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.viewer
        )
        self.assertEqual(ws_mem.role, "admin")

    def test_ws_admin_can_deactivate_workspace_member(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_deactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.viewer.id,
                },
            )
        )
        self.assertEqual(response.status_code, 302)
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.viewer
        )
        self.assertFalse(ws_mem.is_active)

    def test_ws_admin_can_reactivate_workspace_member(self):
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.viewer
        )
        ws_mem.is_active = False
        ws_mem.save()

        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_reactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.viewer.id,
                },
            )
        )
        self.assertEqual(response.status_code, 302)
        ws_mem.refresh_from_db()
        self.assertTrue(ws_mem.is_active)

    def test_ws_admin_cannot_manage_other_org_workspace_memberships(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.other_org.slug,
                    "workspace_slug": self.other_ws.slug,
                },
            ),
            {"email": "someuser@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_ws_admin_cannot_change_organization_membership(self):
        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:org_membership_role",
                kwargs={"org_slug": self.org.slug, "user_id": self.viewer.id},
            ),
            {"role": "admin"},
        )
        self.assertEqual(response.status_code, 403)

    def test_ws_admin_cannot_add_member_without_org_membership(self):
        new_user = User.objects.create_user(
            email="noorg@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "noorg@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(
            WorkspaceMembership.objects.filter(
                workspace=self.ws, user=new_user
            ).exists()
        )

    def test_csrf_required_for_ws_admin_add(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.member)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_membership_add",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                },
            ),
            {"email": "newmember@example.com", "role": "member"},
        )
        self.assertEqual(response.status_code, 403)

    def test_csrf_required_for_ws_admin_role(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.member)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_membership_role",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.viewer.id,
                },
            ),
            {"role": "admin"},
        )
        self.assertEqual(response.status_code, 403)


class OwnerProtectionTests(BaseOrgTestCase):
    def test_owner_cannot_change_owner_role(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_role",
                kwargs={"org_slug": self.org.slug, "user_id": self.owner.id},
            ),
            {"role": "viewer"},
        )
        self.assertEqual(response.status_code, 302)
        self.org.refresh_from_db()
        self.assertEqual(self.org.owner, self.owner)

    def test_owner_cannot_deactivate_self(self):
        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:org_membership_deactivate",
                kwargs={"org_slug": self.org.slug, "user_id": self.owner.id},
            )
        )
        self.assertEqual(response.status_code, 302)
        self.org.refresh_from_db()
        self.assertEqual(self.org.owner, self.owner)

    def test_csrf_required_for_org_membership_deactivate(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            reverse(
                "organizations:org_membership_deactivate",
                kwargs={"org_slug": self.org.slug, "user_id": self.member.id},
            ),
        )
        self.assertEqual(response.status_code, 403)

    def test_csrf_required_for_org_membership_reactivate(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(
            reverse(
                "organizations:org_membership_reactivate",
                kwargs={"org_slug": self.org.slug, "user_id": self.member.id},
            ),
        )
        self.assertEqual(response.status_code, 403)

    def test_csrf_required_for_ws_membership_deactivate(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.member)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_membership_deactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.viewer.id,
                },
            ),
        )
        self.assertEqual(response.status_code, 403)

    def test_csrf_required_for_ws_membership_reactivate(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.member)
        response = csrf_client.post(
            reverse(
                "organizations:workspace_membership_reactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.viewer.id,
                },
            ),
        )
        self.assertEqual(response.status_code, 403)

    def test_ws_admin_cannot_deactivate_organization_owner(self):
        ws_mem = WorkspaceMembership.objects.get(
            workspace=self.ws, user=self.owner
        )
        ws_mem.role = "admin"
        ws_mem.save()

        self.client.force_login(self.member)
        response = self.client.post(
            reverse(
                "organizations:workspace_membership_deactivate",
                kwargs={
                    "org_slug": self.org.slug,
                    "workspace_slug": self.ws.slug,
                    "user_id": self.owner.id,
                },
            )
        )
        self.assertEqual(response.status_code, 403)  # Workspace Admin cannot deactivate org owner
        ws_mem.refresh_from_db()
        self.assertTrue(ws_mem.is_active)
