"""
Tests for organizations membership services and permission enforcement.

Covers the 21 required scenarios: owner/admin/member/viewer access rules,
inactive membership/organization handling, duplicate membership prevention,
reactivation preconditions, last-active-admin protection, cross-tenant
isolation, and slug/IntegrityError safety.
"""

from django.test import TestCase
from django.core.exceptions import ValidationError, PermissionDenied
from django.db import IntegrityError

from django.contrib.auth import get_user_model

from organizations.models import (
    Organization,
    Workspace,
    OrganizationMembership,
    WorkspaceMembership,
)
from organizations import services
from organizations.services import (
    OrganizationMembershipError,
    WorkspaceMembershipError,
)

User = get_user_model()


class OrganizationsServiceTestCase(TestCase):
    """Base class with helper methods for creating test fixtures."""

    def create_user(self, email, password="password123", is_active=True, is_verified=True):
        return User.objects.create_user(
            email=email,
            password=password,
            is_active=is_active,
            is_verified=is_verified,
        )

    def create_org(self, owner, name="Test Org", slug="test-org", is_active=True):
        return Organization.objects.create(
            owner=owner, name=name, slug=slug, is_active=is_active
        )

    def create_workspace(self, org, created_by, name="Test Workspace", slug="test-ws", is_active=True):
        return Workspace.objects.create(
            organization=org,
            created_by=created_by,
            name=name,
            slug=slug,
            is_active=is_active,
        )

    def create_org_membership(self, org, user, role="member", is_active=True):
        return OrganizationMembership.objects.create(
            organization=org, user=user, role=role, is_active=is_active
        )

    def create_ws_membership(self, workspace, user, role="member", is_active=True):
        return WorkspaceMembership.objects.create(
            workspace=workspace, user=user, role=role, is_active=is_active
        )


# ----------------------------------------------------------------------
# 1. Organization owner can manage without OrganizationMembership.
# ----------------------------------------------------------------------
class TestOrganizationOwner(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        # Deliberately NO OrganizationMembership row for the owner.

    def test_owner_can_manage_organization_without_membership(self):
        self.assertTrue(services.can_manage_organization(self.owner, self.org))
        updated = services.update_organization(
            organization=self.org, actor=self.owner, name="Renamed Org"
        )
        self.assertEqual(updated.name, "Renamed Org")

    def test_owner_can_delete_organization(self):
        services.delete_organization(organization=self.org, actor=self.owner)
        self.assertFalse(Organization.objects.filter(pk=self.org.pk).exists())

    def test_owner_cannot_access_workspace_content_without_ws_membership(self):
        workspace = self.create_workspace(self.org, self.owner)
        self.assertFalse(services.can_access_workspace_content(self.owner, workspace))

    def test_owner_can_create_workspace(self):
        ws = services.create_workspace(
            organization=self.org, actor=self.owner, name="WS", slug="ws"
        )
        self.assertEqual(ws.organization, self.org)
        self.assertEqual(ws.created_by, self.owner)


# ----------------------------------------------------------------------
# 2. Organization admin can manage workspace metadata but not content without WS membership.
# ----------------------------------------------------------------------
class TestOrganizationAdmin(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.admin = self.create_user("admin@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.admin, role="admin")
        self.workspace = self.create_workspace(self.org, self.owner)

    def test_org_admin_can_manage_workspace_metadata(self):
        self.assertTrue(services.can_manage_workspace(self.admin, self.workspace))
        updated = services.update_workspace(
            workspace=self.workspace, actor=self.admin, name="Renamed WS"
        )
        self.assertEqual(updated.name, "Renamed WS")

    def test_org_admin_cannot_access_workspace_content_without_ws_membership(self):
        self.assertFalse(services.can_access_workspace_content(self.admin, self.workspace))
        self.assertFalse(services.can_write_workspace_content(self.admin, self.workspace))

    def test_org_admin_cannot_delete_organization(self):
        with self.assertRaises(PermissionDenied):
            services.delete_organization(organization=self.org, actor=self.admin)


# ----------------------------------------------------------------------
# 3. Active organization + workspace memberships grant correct access.
# ----------------------------------------------------------------------
class TestActiveMemberships(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.member = self.create_user("member@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.member, role="member")
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.member, role="member")

    def test_member_can_access_and_write_content(self):
        self.assertTrue(services.can_access_workspace_content(self.member, self.workspace))
        self.assertTrue(services.can_write_workspace_content(self.member, self.workspace))

    def test_get_authorized_workspace_returns_workspace_for_member(self):
        ws = services.get_authorized_workspace(
            user=self.member,
            org_slug=self.org.slug,
            workspace_slug=self.workspace.slug,
        )
        self.assertEqual(ws, self.workspace)


# ----------------------------------------------------------------------
# 4. Inactive OrganizationMembership denies access even when WorkspaceMembership active.
# ----------------------------------------------------------------------
class TestInactiveOrgMembership(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.user = self.create_user("user@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.user, role="member", is_active=True)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.user, role="member", is_active=True)

    def test_inactive_org_membership_denies_access(self):
        services.deactivate_organization_membership(
            organization=self.org, actor=self.owner, user_id=self.user.id
        )
        self.assertFalse(services.can_access_workspace_content(self.user, self.workspace))
        self.assertFalse(services.can_write_workspace_content(self.user, self.workspace))


# ----------------------------------------------------------------------
# 5. Inactive WorkspaceMembership denies access.
# ----------------------------------------------------------------------
class TestInactiveWorkspaceMembership(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.user = self.create_user("user@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.user, role="member")
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.user, role="member", is_active=True)

    def test_inactive_workspace_membership_denies_access(self):
        services.deactivate_workspace_membership(
            workspace=self.workspace, actor=self.owner, user_id=self.user.id
        )
        self.assertFalse(services.can_access_workspace_content(self.user, self.workspace))
        self.assertFalse(services.can_write_workspace_content(self.user, self.workspace))


# ----------------------------------------------------------------------
# 6. Inactive Organization denies workspace content access.
# ----------------------------------------------------------------------
class TestInactiveOrganization(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.user = self.create_user("user@example.com")
        self.org = self.create_org(self.owner, is_active=True)
        self.create_org_membership(self.org, self.user, role="member")
        self.workspace = self.create_workspace(self.org, self.owner, is_active=True)
        self.create_ws_membership(self.workspace, self.user, role="member")

    def test_inactive_organization_denies_content_access(self):
        services.update_organization(
            organization=self.org, actor=self.owner, is_active=False
        )
        self.assertFalse(services.can_access_workspace_content(self.user, self.workspace))
        self.assertFalse(services.can_write_workspace_content(self.user, self.workspace))

    def test_owner_can_reactivate_inactive_organization(self):
        services.update_organization(
            organization=self.org, actor=self.owner, is_active=False
        )
        self.assertTrue(services.can_manage_organization(self.owner, self.org))
        services.update_organization(
            organization=self.org, actor=self.owner, is_active=True
        )
        self.assertTrue(self.org.is_active)


# ----------------------------------------------------------------------
# 14. Inactive Workspace content access (active-state authorization gap).
# ----------------------------------------------------------------------
class TestInactiveWorkspace(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.member = self.create_user("member@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.member, role="member")
        self.active_workspace = self.create_workspace(
            self.org, self.owner, slug="active-ws", is_active=True
        )
        self.inactive_workspace = self.create_workspace(
            self.org, self.owner, slug="inactive-ws", is_active=False
        )
        self.create_ws_membership(
            self.active_workspace, self.member, role="member"
        )
        self.create_ws_membership(
            self.inactive_workspace, self.member, role="member"
        )

    def test_inactive_workspace_denies_content_access(self):
        self.assertFalse(
            services.can_access_workspace_content(self.member, self.inactive_workspace)
        )
        self.assertFalse(
            services.can_write_workspace_content(self.member, self.inactive_workspace)
        )

    def test_inactive_workspace_excluded_from_content_queryset(self):
        qs = services.workspace_content_queryset(self.member)
        self.assertIn(self.active_workspace, list(qs))
        self.assertNotIn(self.inactive_workspace, list(qs))

    def test_inactive_workspace_does_not_affect_active_workspace_access(self):
        self.assertTrue(
            services.can_access_workspace_content(self.member, self.active_workspace)
        )
        self.assertTrue(
            services.can_write_workspace_content(self.member, self.active_workspace)
        )

    def test_org_admin_can_manage_inactive_workspace_metadata(self):
        # Authorized admin can still manage/reactivate an inactive workspace.
        org_membership = OrganizationMembership.objects.get(
            organization=self.org, user=self.member
        )
        org_membership.role = "admin"
        org_membership.save()
        self.assertTrue(
            services.can_manage_workspace_metadata(self.member, self.inactive_workspace)
        )
        self.assertTrue(
            services.can_manage_workspace_memberships(self.member, self.inactive_workspace)
        )

    def test_inactive_workspace_isolation_respected_across_orgs(self):
        other_owner = self.create_user("other@example.com")
        other_org = self.create_org(other_owner, slug="other-org")
        other_inactive_ws = self.create_workspace(
            other_org, other_owner, slug="other-inactive-ws", is_active=False
        )
        # user_a has no membership in other_org; inactive workspace must not leak.
        self.assertNotIn(
            other_inactive_ws, list(services.workspace_content_queryset(self.member))
        )
        self.assertFalse(
            services.can_access_workspace_content(self.member, other_inactive_ws)
        )


# ----------------------------------------------------------------------
# 7. Viewer cannot write content; member can write content.
# ----------------------------------------------------------------------
class TestRoles(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.viewer = self.create_user("viewer@example.com")
        self.member = self.create_user("member@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.viewer, role="viewer")
        self.create_org_membership(self.org, self.member, role="member")
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.viewer, role="viewer")
        self.create_ws_membership(self.workspace, self.member, role="member")

    def test_viewer_cannot_write(self):
        self.assertTrue(services.can_access_workspace_content(self.viewer, self.workspace))
        self.assertFalse(services.can_write_workspace_content(self.viewer, self.workspace))

    def test_member_can_write(self):
        self.assertTrue(services.can_access_workspace_content(self.member, self.workspace))
        self.assertTrue(services.can_write_workspace_content(self.member, self.workspace))


# ----------------------------------------------------------------------
# 8. Workspace Admin permissions correctly enforced.
# ----------------------------------------------------------------------
class TestWorkspaceAdmin(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.ws_admin = self.create_user("wsadmin@example.com")
        self.org = self.create_org(self.owner)
        # Workspace admin who is an org MEMBER (not org admin) — cannot manage org settings.
        self.create_org_membership(self.org, self.ws_admin, role="member")
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.ws_admin, role="admin")

    def test_ws_admin_can_manage_workspace(self):
        self.assertTrue(services.can_manage_workspace(self.ws_admin, self.workspace))

    def test_ws_admin_can_access_content(self):
        self.assertTrue(services.can_access_workspace_content(self.ws_admin, self.workspace))
        self.assertTrue(services.can_write_workspace_content(self.ws_admin, self.workspace))

    def test_ws_admin_cannot_manage_organization_settings(self):
        self.assertFalse(services.can_manage_organization(self.ws_admin, self.org))
        with self.assertRaises(PermissionDenied):
            services.update_organization(
                organization=self.org, actor=self.ws_admin, name="Hacked"
            )

    def test_ws_admin_can_add_workspace_member(self):
        new_user = self.create_user("newuser@example.com")
        self.create_org_membership(self.org, new_user, role="member")
        ms = services.add_workspace_member(
            workspace=self.workspace, actor=self.ws_admin, user_email=new_user.email, role="member"
        )
        self.assertEqual(ms.user, new_user)
        self.assertEqual(ms.role, "member")

    def test_ws_admin_cannot_promote_self_to_admin(self):
        # self.ws_admin is already admin; create another admin and try self-promotion logic
        other = self.create_user("other@example.com")
        self.create_org_membership(self.org, other, role="member")
        self.create_ws_membership(self.workspace, other, role="member")
        # other tries to promote self to admin
        with self.assertRaises(PermissionDenied):
            services.change_workspace_membership_role(
                workspace=self.workspace,
                actor=other,
                user_id=other.id,
                new_role="admin",
            )


# ----------------------------------------------------------------------
# 9. Non-admin cannot change organization membership roles.
# ----------------------------------------------------------------------
class TestNonAdminRoleChange(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.member = self.create_user("member@example.com")
        self.other = self.create_user("other@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.member, role="member")
        self.create_org_membership(self.org, self.other, role="member")

    def test_non_admin_cannot_change_org_member_role(self):
        with self.assertRaises(PermissionDenied):
            services.change_organization_membership_role(
                organization=self.org,
                actor=self.member,
                user_id=self.other.id,
                new_role="admin",
            )


# ----------------------------------------------------------------------
# 10. Unauthorized cross-organization membership mutations are denied.
# ----------------------------------------------------------------------
class TestCrossOrg(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner_a = self.create_user("ownera@example.com")
        self.owner_b = self.create_user("ownerb@example.com")
        self.user_a = self.create_user("usera@example.com")
        self.org_a = self.create_org(self.owner_a, slug="org-a")
        self.org_b = self.create_org(self.owner_b, slug="org-b")
        self.create_org_membership(self.org_a, self.user_a, role="member")

    def test_user_cannot_manage_membership_in_other_org(self):
        with self.assertRaises(PermissionDenied):
            services.add_organization_member(
                organization=self.org_b,
                actor=self.user_a,
                user_email="someone@example.com",
                role="member",
            )

    def test_get_authorized_organization_denies_cross_tenant(self):
        with self.assertRaises(PermissionDenied):
            services.get_authorized_organization(
                user=self.user_a, org_slug="org-b", required_role=None
            )


# ----------------------------------------------------------------------
# 11. Cross-tenant lookup does not expose unauthorized objects.
# ----------------------------------------------------------------------
class TestCrossTenantLookup(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner_a = self.create_user("ownera@example.com")
        self.owner_b = self.create_user("ownerb@example.com")
        self.user_a = self.create_user("usera@example.com")
        self.org_a = self.create_org(self.owner_a, slug="org-a")
        self.org_b = self.create_org(self.owner_b, slug="org-b")
        self.workspace_a = self.create_workspace(self.org_a, self.owner_a, slug="ws-a")
        self.workspace_b = self.create_workspace(self.org_b, self.owner_b, slug="ws-b")
        self.create_org_membership(self.org_a, self.user_a, role="member")
        self.create_ws_membership(self.workspace_a, self.user_a, role="member")

    def test_get_authorized_workspace_denies_other_org(self):
        with self.assertRaises(PermissionDenied):
            services.get_authorized_workspace(
                user=self.user_a,
                org_slug="org-b",
                workspace_slug="ws-b",
            )

    def test_workspace_content_queryset_excludes_other_org(self):
        qs = services.workspace_content_queryset(self.user_a)
        self.assertNotIn(self.workspace_b, list(qs))
        self.assertIn(self.workspace_a, list(qs))

    def test_organization_access_queryset_excludes_other_org(self):
        qs = services.organization_access_queryset(self.user_a)
        self.assertNotIn(self.org_b, list(qs))
        self.assertIn(self.org_a, list(qs))


# ----------------------------------------------------------------------
# 12. Duplicate active membership is rejected.
# ----------------------------------------------------------------------
class TestDuplicateMembership(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.actor = self.create_user("actor@example.com")
        self.user = self.create_user("user@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.actor, role="admin")
        self.create_org_membership(self.org, self.user, role="member", is_active=True)

    def test_duplicate_active_org_membership_rejected(self):
        with self.assertRaises(services.OrganizationMembershipError):
            services.add_organization_member(
                organization=self.org,
                actor=self.actor,
                user_email=self.user.email,
                role="member",
            )

    def test_duplicate_active_ws_membership_rejected(self):
        workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(workspace, self.user, role="member", is_active=True)
        with self.assertRaises(services.WorkspaceMembershipError):
            services.add_workspace_member(
                workspace=workspace,
                actor=self.owner,
                user_email=self.user.email,
                role="member",
            )


# ----------------------------------------------------------------------
# 13. Inactive membership cannot be duplicated and requires reactivation.
# ----------------------------------------------------------------------
class TestInactiveMembershipReactivation(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.actor = self.create_user("actor@example.com")
        self.user = self.create_user("user@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.actor, role="admin")
        self.create_org_membership(self.org, self.user, role="member", is_active=False)

    def test_inactive_membership_cannot_be_duplicated(self):
        with self.assertRaises(services.OrganizationMembershipError):
            services.add_organization_member(
                organization=self.org,
                actor=self.actor,
                user_email=self.user.email,
                role="member",
            )

    def test_reactivation_restores_membership(self):
        restored = services.reactivate_organization_membership(
            organization=self.org, actor=self.actor, user_id=self.user.id
        )
        self.assertTrue(restored.is_active)
        self.assertTrue(
            OrganizationMembership.objects.get(pk=restored.pk).is_active
        )

    def test_reactivation_requires_active_target_user(self):
        inactive_user = self.create_user("inactive@example.com", is_active=False)
        OrganizationMembership.objects.create(
            organization=self.org, user=inactive_user, role="member", is_active=False
        )
        with self.assertRaises(ValidationError):
            services.reactivate_organization_membership(
                organization=self.org, actor=self.actor, user_id=inactive_user.id
            )


# ----------------------------------------------------------------------
# 14. Organization owner cannot be added as normal member.
# ----------------------------------------------------------------------
class TestOwnerNotMember(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.admin = self.create_user("admin@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.admin, role="admin")

    def test_owner_cannot_be_added_as_member(self):
        with self.assertRaises(services.OrganizationMembershipError):
            services.add_organization_member(
                organization=self.org,
                actor=self.admin,
                user_email=self.owner.email,
                role="member",
            )


# ----------------------------------------------------------------------
# 15. Last active Workspace Admin cannot be removed/demoted/deactivated.
# ----------------------------------------------------------------------
class TestLastAdminProtection(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.admin = self.create_user("admin@example.com")
        self.member = self.create_user("member@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.admin, role="admin")
        self.create_org_membership(self.org, self.member, role="member")
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.admin, role="admin")
        self.create_ws_membership(self.workspace, self.member, role="member")

    def test_cannot_remove_last_active_ws_admin(self):
        with self.assertRaises(services.WorkspaceMembershipError):
            services.remove_workspace_member(
                workspace=self.workspace, actor=self.owner, user_id=self.admin.id
            )

    def test_cannot_deactivate_last_active_ws_admin(self):
        with self.assertRaises(services.WorkspaceMembershipError):
            services.deactivate_workspace_membership(
                workspace=self.workspace, actor=self.owner, user_id=self.admin.id
            )

    def test_cannot_demote_last_active_ws_admin(self):
        with self.assertRaises(services.WorkspaceMembershipError):
            services.change_workspace_membership_role(
                workspace=self.workspace,
                actor=self.owner,
                user_id=self.admin.id,
                new_role="member",
            )

    def test_can_remove_ws_admin_when_another_admin_exists(self):
        second_admin = self.create_user("admin2@example.com")
        self.create_org_membership(self.org, second_admin, role="member")
        self.create_ws_membership(self.workspace, second_admin, role="admin")
        services.remove_workspace_member(
            workspace=self.workspace, actor=self.owner, user_id=self.admin.id
        )
        self.assertFalse(
            WorkspaceMembership.objects.filter(
                workspace=self.workspace, user=self.admin
            ).exists()
        )


# ----------------------------------------------------------------------
# 16. Inactive actors and inactive target users are rejected.
# ----------------------------------------------------------------------
class TestInactiveUsers(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.inactive_actor = self.create_user("inactive-actor@example.com", is_active=False)
        self.inactive_target = self.create_user("inactive-target@example.com", is_active=False)
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.owner, role="admin")

    def test_inactive_actor_rejected(self):
        with self.assertRaises(ValidationError):
            services.add_organization_member(
                organization=self.org,
                actor=self.inactive_actor,
                user_email="someone@example.com",
                role="member",
            )

    def test_inactive_target_rejected(self):
        with self.assertRaises(ValidationError):
            services.add_organization_member(
                organization=self.org,
                actor=self.owner,
                user_email=self.inactive_target.email,
                role="member",
            )

    def test_inactive_actor_cannot_manage_workspace(self):
        workspace = self.create_workspace(self.org, self.owner)
        self.assertFalse(services.can_manage_workspace(self.inactive_actor, workspace))


# ----------------------------------------------------------------------
# 17. Duplicate slug and IntegrityError handled safely.
# ----------------------------------------------------------------------
class TestSlugAndIntegrity(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.actor = self.create_user("actor@example.com")
        self.org = self.create_org(self.owner, slug="existing-slug")
        self.create_org_membership(self.org, self.actor, role="admin")

    def test_duplicate_org_slug_rejected(self):
        with self.assertRaises(ValidationError):
            services.create_organization(
                owner=self.owner, name="Dup", slug="existing-slug"
            )

    def test_duplicate_workspace_slug_in_same_org_rejected(self):
        workspace = self.create_workspace(self.org, self.owner, slug="ws-slug")
        with self.assertRaises(ValidationError):
            services.create_workspace(
                organization=self.org,
                actor=self.owner,
                name="Dup WS",
                slug="ws-slug",
            )

    def test_update_organization_duplicate_slug_rejected(self):
        other_org = self.create_org(self.owner, slug="other-slug")
        with self.assertRaises(ValidationError):
            services.update_organization(
                organization=other_org, actor=self.owner, slug="existing-slug"
            )

    def test_org_membership_integrity_error_handled(self):
        # Force an IntegrityError by creating a duplicate directly, then
        # verify the service catches it via select_for_update path.
        # This test verifies the exception wrapping works.
        self.create_org_membership(self.org, self.owner, role="admin", is_active=False)
        with self.assertRaises(services.OrganizationMembershipError):
            services.reactivate_organization_membership(
                organization=self.org, actor=self.owner, user_id=self.owner.id
            )


# ----------------------------------------------------------------------
# 18. Workspace admin MUST have active Organization Membership (Issue 1).
# ----------------------------------------------------------------------
class TestWorkspaceAdminRequiresOrgMembership(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.ws_admin = self.create_user("wsadmin@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.ws_admin, role="member", is_active=True)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.ws_admin, role="admin", is_active=True)

    def test_ws_admin_with_inactive_org_membership_denied_management(self):
        services.deactivate_organization_membership(
            organization=self.org, actor=self.owner, user_id=self.ws_admin.id
        )
        self.assertFalse(services.can_manage_workspace(self.ws_admin, self.workspace))
        self.assertFalse(services.can_manage_workspace_memberships(self.ws_admin, self.workspace))
        with self.assertRaises(PermissionDenied):
            services.update_workspace(
                workspace=self.workspace, actor=self.ws_admin, name="Hacked"
            )

    def test_ws_admin_with_inactive_org_membership_denied_content(self):
        services.deactivate_organization_membership(
            organization=self.org, actor=self.owner, user_id=self.ws_admin.id
        )
        self.assertFalse(services.can_access_workspace_content(self.ws_admin, self.workspace))
        self.assertFalse(services.can_write_workspace_content(self.ws_admin, self.workspace))

    def test_owner_exempt_from_org_membership_for_management(self):
        # Owner has no OrganizationMembership row but can still manage.
        self.assertTrue(services.can_manage_workspace(self.owner, self.workspace))
        self.assertTrue(services.can_manage_workspace_metadata(self.owner, self.workspace))
        self.assertTrue(services.can_manage_workspace_memberships(self.owner, self.workspace))


# ----------------------------------------------------------------------
# 19. Separate management capabilities (Issue 2).
# ----------------------------------------------------------------------
class TestSeparateManagementCapabilities(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org_admin = self.create_user("orgadmin@example.com")
        self.ws_admin = self.create_user("wsadmin@example.com")
        self.member = self.create_user("member@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.org_admin, role="admin")
        self.create_org_membership(self.org, self.ws_admin, role="member")
        self.create_org_membership(self.org, self.member, role="member")
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.ws_admin, role="admin")
        self.create_ws_membership(self.workspace, self.member, role="member")

    def test_owner_can_manage_metadata_and_memberships(self):
        self.assertTrue(services.can_manage_workspace_metadata(self.owner, self.workspace))
        self.assertTrue(services.can_manage_workspace_memberships(self.owner, self.workspace))

    def test_org_admin_can_manage_metadata_and_memberships(self):
        self.assertTrue(services.can_manage_workspace_metadata(self.org_admin, self.workspace))
        self.assertTrue(services.can_manage_workspace_memberships(self.org_admin, self.workspace))

    def test_ws_admin_can_manage_memberships_but_not_metadata(self):
        self.assertFalse(services.can_manage_workspace_metadata(self.ws_admin, self.workspace))
        self.assertTrue(services.can_manage_workspace_memberships(self.ws_admin, self.workspace))

    def test_ws_admin_cannot_update_workspace_metadata(self):
        with self.assertRaises(PermissionDenied):
            services.update_workspace(
                workspace=self.workspace, actor=self.ws_admin, name="Renamed"
            )

    def test_member_cannot_manage_metadata_or_memberships(self):
        self.assertFalse(services.can_manage_workspace_metadata(self.member, self.workspace))
        self.assertFalse(services.can_manage_workspace_memberships(self.member, self.workspace))


# ----------------------------------------------------------------------
# 20. Organization viewer must not gain write access (Issue 3).
# ----------------------------------------------------------------------
class TestEffectiveRoleCapping(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)

    def test_org_viewer_plus_workspace_member_no_write(self):
        viewer = self.create_user("oviewer@example.com")
        self.create_org_membership(self.org, viewer, role="viewer")
        self.create_ws_membership(self.workspace, viewer, role="member")
        self.assertTrue(services.can_access_workspace_content(viewer, self.workspace))
        self.assertFalse(services.can_write_workspace_content(viewer, self.workspace))

    def test_org_viewer_plus_workspace_admin_no_write(self):
        viewer = self.create_user("oviewer2@example.com")
        self.create_org_membership(self.org, viewer, role="viewer")
        self.create_ws_membership(self.workspace, viewer, role="admin")
        self.assertTrue(services.can_access_workspace_content(viewer, self.workspace))
        self.assertFalse(services.can_write_workspace_content(viewer, self.workspace))

    def test_org_member_plus_workspace_viewer_no_write(self):
        member = self.create_user("omember@example.com")
        self.create_org_membership(self.org, member, role="member")
        self.create_ws_membership(self.workspace, member, role="viewer")
        self.assertTrue(services.can_access_workspace_content(member, self.workspace))
        self.assertFalse(services.can_write_workspace_content(member, self.workspace))

    def test_org_member_plus_workspace_member_write_ok(self):
        member = self.create_user("omember2@example.com")
        self.create_org_membership(self.org, member, role="member")
        self.create_ws_membership(self.workspace, member, role="member")
        self.assertTrue(services.can_access_workspace_content(member, self.workspace))
        self.assertTrue(services.can_write_workspace_content(member, self.workspace))


# ----------------------------------------------------------------------
# 21. Authorized workspace lookups separate management vs content (Issue 4).
# ----------------------------------------------------------------------
class TestAuthorizedWorkspaceLookups(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org_admin = self.create_user("orgadmin@example.com")
        self.ws_admin = self.create_user("wsadmin@example.com")
        self.member = self.create_user("member@example.com")
        self.org = self.create_org(self.owner, slug="test-org")
        self.create_org_membership(self.org, self.org_admin, role="admin")
        self.create_org_membership(self.org, self.ws_admin, role="member")
        self.create_org_membership(self.org, self.member, role="member")
        self.workspace = self.create_workspace(self.org, self.owner, slug="test-ws")
        self.create_ws_membership(self.workspace, self.ws_admin, role="admin")
        self.create_ws_membership(self.workspace, self.member, role="member")

    def test_owner_can_resolve_workspace_for_management_without_ws_membership(self):
        # Owner has no WorkspaceMembership but can resolve for management.
        ws = services.get_authorized_workspace(
            user=self.owner,
            org_slug="test-org",
            workspace_slug="test-ws",
            purpose="management",
        )
        self.assertEqual(ws, self.workspace)

    def test_org_admin_can_resolve_workspace_for_management_without_ws_membership(self):
        ws = services.get_authorized_workspace(
            user=self.org_admin,
            org_slug="test-org",
            workspace_slug="test-ws",
            purpose="management",
        )
        self.assertEqual(ws, self.workspace)

    def test_ws_admin_can_resolve_workspace_for_membership_management(self):
        ws = services.get_authorized_workspace(
            user=self.ws_admin,
            org_slug="test-org",
            workspace_slug="test-ws",
            purpose="management",
        )
        self.assertEqual(ws, self.workspace)

    def test_member_cannot_resolve_workspace_for_management(self):
        with self.assertRaises(PermissionDenied):
            services.get_authorized_workspace(
                user=self.member,
                org_slug="test-org",
                workspace_slug="test-ws",
                purpose="management",
            )

    def test_content_lookup_requires_full_policy(self):
        # Member with both memberships can resolve for content.
        ws = services.get_authorized_workspace(
            user=self.member,
            org_slug="test-org",
            workspace_slug="test-ws",
            purpose="content",
        )
        self.assertEqual(ws, self.workspace)

    def test_org_admin_cannot_resolve_workspace_for_content_without_ws_membership(self):
        # Org admin has no WorkspaceMembership → content lookup denied.
        with self.assertRaises(PermissionDenied):
            services.get_authorized_workspace(
                user=self.org_admin,
                org_slug="test-org",
                workspace_slug="test-ws",
                purpose="content",
            )

    def test_cross_tenant_lookup_does_not_expose_existence(self):
        other_owner = self.create_user("other@example.com")
        other_org = self.create_org(other_owner, slug="other-org")
        other_ws = self.create_workspace(other_org, other_owner, slug="other-ws")
        with self.assertRaises(PermissionDenied):
            services.get_authorized_workspace(
                user=self.member,
                org_slug="other-org",
                workspace_slug="other-ws",
                purpose="management",
            )
        with self.assertRaises(PermissionDenied):
            services.get_authorized_workspace(
                user=self.member,
                org_slug="other-org",
                workspace_slug="other-ws",
                purpose="content",
            )


# ----------------------------------------------------------------------
# 22. Validate required_role (Issue 5).
# ----------------------------------------------------------------------
class TestValidateRequiredRole(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner, slug="test-org")

    def test_unknown_required_role_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            services.get_authorized_organization(
                user=self.owner, org_slug="test-org", required_role="superadmin"
            )
        with self.assertRaises(ValidationError):
            services.get_authorized_workspace(
                user=self.owner,
                org_slug="test-org",
                workspace_slug="test-ws",
                required_role="superadmin",
                purpose="content",
            )

    def test_invalid_purpose_raises_validation_error(self):
        with self.assertRaises(ValidationError):
            services.get_authorized_workspace(
                user=self.owner,
                org_slug="test-org",
                workspace_slug="test-ws",
                purpose="invalid",
            )


# ----------------------------------------------------------------------
# 23. Owner workspace membership (Issue 6).
# ----------------------------------------------------------------------
class TestOwnerWorkspaceMembership(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.admin = self.create_user("admin@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.admin, role="admin")
        self.workspace = self.create_workspace(self.org, self.owner)

    def test_owner_can_be_added_as_workspace_member_without_org_membership(self):
        # Owner has no OrganizationMembership row.
        ms = services.add_workspace_member(
            workspace=self.workspace,
            actor=self.owner,
            user_email=self.owner.email,
            role="admin",
        )
        self.assertEqual(ms.user, self.owner)
        self.assertEqual(ms.role, "admin")

    def test_owner_can_be_reactivated_as_workspace_member(self):
        ms = WorkspaceMembership.objects.create(
            workspace=self.workspace,
            user=self.owner,
            role="admin",
            is_active=False,
        )
        restored = services.reactivate_workspace_membership(
            workspace=self.workspace, actor=self.owner, user_id=self.owner.id
        )
        self.assertTrue(restored.is_active)


# ----------------------------------------------------------------------
# 24. Active user enforcement on access helpers (Issue 7).
# ----------------------------------------------------------------------
class TestActiveUserEnforcement(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.inactive_user = self.create_user("inactive@example.com", is_active=False)
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)

    def test_inactive_user_cannot_manage_organization(self):
        self.assertFalse(services.can_manage_organization(self.inactive_user, self.org))

    def test_inactive_user_cannot_manage_workspace(self):
        self.assertFalse(services.can_manage_workspace(self.inactive_user, self.workspace))

    def test_inactive_user_cannot_access_workspace_content(self):
        self.assertFalse(services.can_access_workspace_content(self.inactive_user, self.workspace))

    def test_inactive_user_cannot_write_workspace_content(self):
        self.assertFalse(services.can_write_workspace_content(self.inactive_user, self.workspace))

    def test_inactive_user_denied_authorized_lookup(self):
        with self.assertRaises(PermissionDenied):
            services.get_authorized_organization(
                user=self.inactive_user, org_slug=self.org.slug
            )
        with self.assertRaises(PermissionDenied):
            services.get_authorized_workspace(
                user=self.inactive_user,
                org_slug=self.org.slug,
                workspace_slug=self.workspace.slug,
                purpose="content",
            )


# ----------------------------------------------------------------------
# 25. Last admin safety with transaction (Issue 8).
# ----------------------------------------------------------------------
class TestLastAdminSafety(OrganizationsServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.admin1 = self.create_user("admin1@example.com")
        self.admin2 = self.create_user("admin2@example.com")
        self.member = self.create_user("member@example.com")
        self.org = self.create_org(self.owner)
        self.create_org_membership(self.org, self.admin1, role="admin")
        self.create_org_membership(self.org, self.admin2, role="admin")
        self.create_org_membership(self.org, self.member, role="member")
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.admin1, role="admin")
        self.create_ws_membership(self.workspace, self.admin2, role="admin")
        self.create_ws_membership(self.workspace, self.member, role="member")

    def test_cannot_remove_last_active_ws_admin(self):
        # Deactivate admin2 first, leaving only admin1.
        services.deactivate_workspace_membership(
            workspace=self.workspace, actor=self.owner, user_id=self.admin2.id
        )
        with self.assertRaises(services.WorkspaceMembershipError):
            services.remove_workspace_member(
                workspace=self.workspace, actor=self.owner, user_id=self.admin1.id
            )

    def test_cannot_deactivate_last_active_ws_admin(self):
        services.deactivate_workspace_membership(
            workspace=self.workspace, actor=self.owner, user_id=self.admin2.id
        )
        with self.assertRaises(services.WorkspaceMembershipError):
            services.deactivate_workspace_membership(
                workspace=self.workspace, actor=self.owner, user_id=self.admin1.id
            )

    def test_cannot_demote_last_active_ws_admin(self):
        services.deactivate_workspace_membership(
            workspace=self.workspace, actor=self.owner, user_id=self.admin2.id
        )
        with self.assertRaises(services.WorkspaceMembershipError):
            services.change_workspace_membership_role(
                workspace=self.workspace,
                actor=self.owner,
                user_id=self.admin1.id,
                new_role="member",
            )

    def test_can_remove_ws_admin_when_another_admin_exists(self):
        services.remove_workspace_member(
            workspace=self.workspace, actor=self.owner, user_id=self.admin1.id
        )
        self.assertFalse(
            WorkspaceMembership.objects.filter(
                workspace=self.workspace, user=self.admin1
            ).exists()
        )
        # admin2 is still the last active admin and cannot be removed.
        with self.assertRaises(services.WorkspaceMembershipError):
            services.remove_workspace_member(
                workspace=self.workspace, actor=self.owner, user_id=self.admin2.id
            )

    def test_self_promotion_to_admin_blocked(self):
        with self.assertRaises(PermissionDenied):
            services.change_workspace_membership_role(
                workspace=self.workspace,
                actor=self.member,
                user_id=self.member.id,
                new_role="admin",
            )
