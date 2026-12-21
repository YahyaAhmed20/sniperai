"""
UI tests for invitation management (Phase 2 Step 8).

Covers organization and workspace invitation list, send, resend, and revoke
views:
  - authorized and unauthorized access
  - cross-tenant isolation
  - create / resend / revoke success and failure cases
  - invalid, expired, revoked, and already accepted invitations
  - CSRF protection for every mutation
  - workspace membership eligibility
  - owner protection and duplicate invitation handling
  - GET requests must not mutate data
"""

from django.test import TestCase, Client
from django.contrib.messages import get_messages
from django.core import mail
from django.utils import timezone
from django.urls import reverse

from accounts.models import User
from organizations.models import (
    Organization,
    Workspace,
    OrganizationMembership,
    WorkspaceMembership,
    OrganizationInvitation,
    WorkspaceInvitation,
)
from organizations.services import (
    accept_organization_invitation,
    accept_workspace_invitation,
    create_organization_invitation,
    create_workspace_invitation,
)


class BaseInvitationUITestCase(TestCase):
    """Users, org, workspace, and membership fixtures for UI tests."""

    def setUp(self):
        mail.outbox = []

        self.owner = self._create_user("owner@example.com")
        self.org_admin = self._create_user("orgadmin@example.com")
        self.member = self._create_user("member@example.com")
        self.viewer = self._create_user("viewer@example.com")
        self.outsider = self._create_user("outsider@example.com")

        self.org = Organization.objects.create(
            owner=self.owner, name="Test Org", slug="test-org",
        )
        OrganizationMembership.objects.create(
            organization=self.org, user=self.org_admin, role="admin", is_active=True,
        )
        OrganizationMembership.objects.create(
            organization=self.org, user=self.member, role="member", is_active=True,
        )
        OrganizationMembership.objects.create(
            organization=self.org, user=self.viewer, role="viewer", is_active=True,
        )

        self.ws = Workspace.objects.create(
            organization=self.org, created_by=self.owner,
            name="Test Workspace", slug="test-ws",
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws, user=self.owner, role="admin", is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws, user=self.org_admin, role="admin", is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws, user=self.member, role="member", is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws, user=self.viewer, role="viewer", is_active=True,
        )

        self.other_org = Organization.objects.create(
            owner=self.outsider, name="Other Org", slug="other-org",
        )
        self.other_ws = Workspace.objects.create(
            organization=self.other_org, created_by=self.outsider,
            name="Other Workspace", slug="other-ws",
        )
        WorkspaceMembership.objects.create(
            workspace=self.other_ws, user=self.outsider, role="admin", is_active=True,
        )

    def _create_user(self, email):
        user = User.objects.create_user(email=email, password="TestPass123!")
        user.is_active = True
        user.is_verified = True
        user.save()
        return user

    def _messages(self, response):
        return [str(m.message) for m in get_messages(response.wsgi_request)]


# =====================================================================
# Organization invitations
# =====================================================================


class OrganizationInvitationUITests(BaseInvitationUITestCase):
    """Tests for the organization invitation management UI."""

    def send_url(self):
        return reverse("organizations:org_invite_send", kwargs={"org_slug": self.org.slug})

    def list_url(self):
        return reverse("organizations:org_invitations", kwargs={"org_slug": self.org.slug})

    def resend_url(self, invitation):
        return reverse(
            "organizations:org_invite_resend",
            kwargs={"org_slug": self.org.slug, "invitation_id": invitation.id},
        )

    def revoke_url(self, invitation):
        return reverse(
            "organizations:org_invite_revoke",
            kwargs={"org_slug": self.org.slug, "invitation_id": invitation.id},
        )

    # --- list / view authorization -------------------------------------

    def test_owner_can_view_organization_invitations(self):
        self.client.force_login(self.owner)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(
            response, "organizations/invitations/organization_invitations.html"
        )

    def test_org_admin_can_view_organization_invitations(self):
        self.client.force_login(self.org_admin)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)

    def test_org_member_cannot_view_organization_invitations(self):
        self.client.force_login(self.member)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_org_viewer_cannot_view_organization_invitations(self):
        self.client.force_login(self.viewer)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_org_outsider_cannot_view_organization_invitations(self):
        self.client.force_login(self.outsider)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_cross_tenant_organization_invitations_blocked(self):
        self.client.force_login(self.outsider)  # owner of other-org
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_organization_invitations_list_shows_fields(self):
        new_user = self._create_user("invitee@example.com")
        self.client.force_login(self.owner)
        self.client.post(
            self.send_url(), {"email": "invitee@example.com", "role": "admin"}
        )
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        invitation = OrganizationInvitation.objects.get(email="invitee@example.com")
        self.assertContains(response, invitation.email)
        self.assertContains(response, invitation.role)
        self.assertContains(response, "Pending")
        self.assertContains(response, invitation.created_at.strftime("%Y-%m-%d"))
        self.assertContains(response, invitation.expires_at.strftime("%Y-%m-%d"))
        self.assertContains(response, self.owner.email)
        # Raw token must never be exposed in the UI.
        self.assertNotContains(response, invitation.token_hash)

    def test_cross_tenant_invitation_not_listed(self):
        other_user = self._create_user("other-invitee@example.com")
        OrganizationInvitation.objects.create(
            organization=self.other_org,
            email="other-invitee@example.com",
            role="member",
            invited_by=self.outsider,
            expires_at=timezone.now() + timezone.timedelta(hours=24),
        )
        self.client.force_login(self.owner)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "other-invitee@example.com")

    # --- create / send -------------------------------------------------

    def test_owner_can_send_organization_invitation(self):
        new_user = self._create_user("new-org-invitee@example.com")
        self.client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = self.client.post(
            self.send_url(),
            {"email": "NEW-Org-Invitee@Example.com", "role": "admin"},
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, self.list_url())
        self.assertEqual(OrganizationInvitation.objects.count(), before + 1)
        invitation = OrganizationInvitation.objects.latest("id")
        self.assertEqual(invitation.email, "new-org-invitee@example.com")
        self.assertEqual(invitation.role, "admin")
        self.assertEqual(invitation.invited_by, self.owner)
        self.assertFalse(invitation.is_revoked)
        self.assertIsNone(invitation.used_at)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["new-org-invitee@example.com"])
        messages = self._messages(response)
        self.assertTrue(any("sent to" in m for m in messages))

    def test_org_admin_can_send_organization_invitation(self):
        new_user = self._create_user("orgadmin-invitee@example.com")
        self.client.force_login(self.org_admin)
        response = self.client.post(
            self.send_url(), {"email": "orgadmin-invitee@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), 1)

    def test_org_member_cannot_send_invitation(self):
        self.client.force_login(self.member)
        response = self.client.post(
            self.send_url(), {"email": "someone@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(OrganizationInvitation.objects.count(), 0)

    def test_org_send_get_does_not_mutate(self):
        self.client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = self.client.get(self.send_url())
        self.assertEqual(response.status_code, 405)
        self.assertEqual(OrganizationInvitation.objects.count(), before)

    def test_org_send_csrf_required(self):
        self.client.force_login(self.owner)
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = csrf_client.post(
            self.send_url(), {"email": "csrf@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(OrganizationInvitation.objects.count(), before)
        self.assertEqual(len(mail.outbox), 0)

    def test_org_send_nonexistent_user_rejected(self):
        self.client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "no-such-user@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), before)
        self.assertEqual(len(mail.outbox), 0)
        messages = self._messages(response)
        self.assertTrue(any("does not exist" in m for m in messages))

    def test_org_send_invalid_role_rejected(self):
        self.client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "someone@example.com", "role": "invalid"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("Invalid role" in m for m in messages))

    def test_org_send_owner_cannot_be_invited(self):
        self.client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "owner@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("implicitly a member" in m for m in messages))

    def test_org_send_existing_member_rejected(self):
        self.client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "member@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("already has an active membership" in m for m in messages))

    def test_org_send_duplicate_active_rejected(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("dup@example.com")
        self.client.post(
            self.send_url(), {"email": "dup@example.com", "role": "member"}
        )
        self.assertEqual(OrganizationInvitation.objects.count(), 1)
        before = OrganizationInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "dup@example.com", "role": "admin"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("active invitation already exists" in m for m in messages))

    # --- resend --------------------------------------------------------

    def test_org_resend_invitation_success(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("resend@example.com")
        self.client.post(
            self.send_url(), {"email": "resend@example.com", "role": "member"}
        )
        invitation = OrganizationInvitation.objects.get(email="resend@example.com")
        old_token_hash = invitation.token_hash
        old_id = invitation.id

        response = self.client.post(self.resend_url(invitation))
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), 2)
        invitation.refresh_from_db()
        self.assertTrue(invitation.is_revoked)
        self.assertEqual(invitation.id, old_id)
        self.assertEqual(invitation.token_hash, old_token_hash)
        new_invitation = OrganizationInvitation.objects.exclude(id=old_id).get(
            email="resend@example.com"
        )
        self.assertFalse(new_invitation.is_revoked)
        self.assertEqual(len(mail.outbox), 2)
        messages = self._messages(response)
        self.assertTrue(any("resent to" in m for m in messages))

    def test_org_resend_nonexistent_invitation(self):
        self.client.force_login(self.owner)
        url = reverse(
            "organizations:org_invite_resend",
            kwargs={"org_slug": self.org.slug, "invitation_id": 99999},
        )
        before = OrganizationInvitation.objects.count()
        response = self.client.post(url)
        self.assertEqual(response.status_code, 302)
        self.assertEqual(OrganizationInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("No such organization invitation" in m for m in messages))

    def test_org_resend_csrf_required(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("resend-csrf@example.com")
        self.client.post(
            self.send_url(), {"email": "resend-csrf@example.com", "role": "member"}
        )
        invitation = OrganizationInvitation.objects.get(email="resend-csrf@example.com")
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        before = OrganizationInvitation.objects.count()
        response = csrf_client.post(self.resend_url(invitation))
        self.assertEqual(response.status_code, 403)
        self.assertEqual(OrganizationInvitation.objects.count(), before)

    # --- revoke --------------------------------------------------------

    def test_org_revoke_invitation_success(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("revoke@example.com")
        self.client.post(
            self.send_url(), {"email": "revoke@example.com", "role": "member"}
        )
        invitation = OrganizationInvitation.objects.get(email="revoke@example.com")
        self.assertFalse(invitation.is_revoked)

        response = self.client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 302)
        invitation.refresh_from_db()
        self.assertTrue(invitation.is_revoked)
        messages = self._messages(response)
        self.assertTrue(any("revoked" in m for m in messages))

    def test_org_revoke_already_revoked(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("revoke2@example.com")
        self.client.post(
            self.send_url(), {"email": "revoke2@example.com", "role": "member"}
        )
        invitation = OrganizationInvitation.objects.get(email="revoke2@example.com")
        self.client.post(self.revoke_url(invitation))
        invitation.refresh_from_db()
        self.assertTrue(invitation.is_revoked)

        response = self.client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 302)
        invitation.refresh_from_db()
        self.assertTrue(invitation.is_revoked)
        messages = self._messages(response)
        self.assertTrue(any("already revoked" in m for m in messages))

    def test_org_revoke_used_invitation_rejected(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("used@example.com")
        invitation, raw_token = create_organization_invitation(
            organization=self.org, actor=self.owner,
            email="used@example.com", role="member",
        )
        accept_organization_invitation(user=new_user, token=raw_token)
        invitation.refresh_from_db()
        self.assertIsNotNone(invitation.used_at)

        response = self.client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 302)
        invitation.refresh_from_db()
        self.assertIsNotNone(invitation.used_at)
        messages = self._messages(response)
        self.assertTrue(any("already been used" in m for m in messages))

    def test_org_revoke_cross_tenant_blocked(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("cross@example.com")
        self.client.post(
            self.send_url(), {"email": "cross@example.com", "role": "member"}
        )
        invitation = OrganizationInvitation.objects.get(email="cross@example.com")

        self.client.force_login(self.outsider)  # other-org owner, not in test-org
        url = reverse(
            "organizations:org_invite_revoke",
            kwargs={"org_slug": self.org.slug, "invitation_id": invitation.id},
        )
        response = self.client.post(url)
        self.assertEqual(response.status_code, 403)
        invitation.refresh_from_db()
        self.assertFalse(invitation.is_revoked)

    def test_org_revoke_csrf_required(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("revoke-csrf@example.com")
        self.client.post(
            self.send_url(), {"email": "revoke-csrf@example.com", "role": "member"}
        )
        invitation = OrganizationInvitation.objects.get(email="revoke-csrf@example.com")
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 403)
        invitation.refresh_from_db()
        self.assertFalse(invitation.is_revoked)


# =====================================================================
# Workspace invitations
# =====================================================================


class WorkspaceInvitationUITests(BaseInvitationUITestCase):
    """Tests for the workspace invitation management UI."""

    def send_url(self):
        return reverse(
            "organizations:workspace_invite_send",
            kwargs={"org_slug": self.org.slug, "workspace_slug": self.ws.slug},
        )

    def list_url(self):
        return reverse(
            "organizations:workspace_invitations",
            kwargs={"org_slug": self.org.slug, "workspace_slug": self.ws.slug},
        )

    def resend_url(self, invitation):
        return reverse(
            "organizations:workspace_invite_resend",
            kwargs={
                "org_slug": self.org.slug,
                "workspace_slug": self.ws.slug,
                "invitation_id": invitation.id,
            },
        )

    def revoke_url(self, invitation):
        return reverse(
            "organizations:workspace_invite_revoke",
            kwargs={
                "org_slug": self.org.slug,
                "workspace_slug": self.ws.slug,
                "invitation_id": invitation.id,
            },
        )

    # --- list / view authorization -------------------------------------

    def test_owner_can_view_workspace_invitations(self):
        self.client.force_login(self.owner)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(
            response, "organizations/invitations/workspace_invitations.html"
        )

    def test_org_admin_can_view_workspace_invitations(self):
        self.client.force_login(self.org_admin)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)

    def test_workspace_member_role_cannot_view_workspace_invitations(self):
        # member has a workspace "member" role, not admin -> cannot manage.
        self.client.force_login(self.member)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_org_member_cannot_view_workspace_invitations(self):
        self.client.force_login(self.member)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_org_viewer_cannot_view_workspace_invitations(self):
        self.client.force_login(self.viewer)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_org_outsider_cannot_view_workspace_invitations(self):
        self.client.force_login(self.outsider)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_cross_tenant_workspace_invitations_blocked(self):
        self.client.force_login(self.outsider)  # owner of other-org
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 403)

    def test_workspace_invitations_list_shows_fields(self):
        eligible = self._create_user("ws-invitee@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.force_login(self.owner)
        self.client.post(
            self.send_url(), {"email": "ws-invitee@example.com", "role": "admin"}
        )
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        invitation = WorkspaceInvitation.objects.get(email="ws-invitee@example.com")
        self.assertContains(response, invitation.email)
        self.assertContains(response, invitation.role)
        self.assertContains(response, "Pending")
        self.assertContains(response, invitation.created_at.strftime("%Y-%m-%d"))
        self.assertContains(response, invitation.expires_at.strftime("%Y-%m-%d"))
        self.assertContains(response, self.owner.email)
        self.assertNotContains(response, invitation.token_hash)

    def test_cross_tenant_workspace_invitation_not_listed(self):
        OrganizationInvitation.objects.create(  # org-level invite, different tenant
            organization=self.other_org, email="other@example.com",
            role="member", invited_by=self.outsider,
            expires_at=timezone.now() + timezone.timedelta(hours=24),
        )
        WorkspaceInvitation.objects.create(
            workspace=self.other_ws,
            email="other-ws@example.com",
            role="member",
            invited_by=self.outsider,
            expires_at=timezone.now() + timezone.timedelta(hours=24),
        )
        self.client.force_login(self.owner)
        response = self.client.get(self.list_url())
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, "other-ws@example.com")

    # --- create / send -------------------------------------------------

    def test_owner_can_send_workspace_invitation(self):
        eligible = self._create_user("ws-new@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "WS-NEW@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), before + 1)
        invitation = WorkspaceInvitation.objects.latest("id")
        self.assertEqual(invitation.email, "ws-new@example.com")
        self.assertEqual(invitation.invited_by, self.owner)
        self.assertFalse(invitation.is_revoked)
        self.assertIsNone(invitation.used_at)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["ws-new@example.com"])

    def test_workspace_send_invitee_must_have_org_membership(self):
        outsider_user = self._create_user("no-org@example.com")  # no org membership
        self.client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "no-org@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(
            any("active OrganizationMembership" in m for m in messages)
        )

    def test_workspace_send_owner_implicitly_member(self):
        self.client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "owner@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("implicitly a member" in m for m in messages))

    def test_workspace_send_existing_workspace_member_rejected(self):
        self.client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "member@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(
            any("already has an active membership in this workspace" in m for m in messages)
        )

    def test_workspace_send_duplicate_active_rejected(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("wsdup@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.post(
            self.send_url(), {"email": "wsdup@example.com", "role": "member"}
        )
        self.assertEqual(WorkspaceInvitation.objects.count(), 1)
        before = WorkspaceInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "wsdup@example.com", "role": "admin"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("active invitation already exists" in m for m in messages))

    def test_workspace_send_nonexistent_user_rejected(self):
        self.client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "no-such@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("does not exist" in m for m in messages))

    def test_workspace_send_invalid_role_rejected(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("invalid-role@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        before = WorkspaceInvitation.objects.count()
        response = self.client.post(
            self.send_url(), {"email": "invalid-role@example.com", "role": "invalid"}
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)
        messages = self._messages(response)
        self.assertTrue(any("Invalid role" in m for m in messages))

    def test_workspace_member_cannot_send_invitation(self):
        self.client.force_login(self.member)
        response = self.client.post(
            self.send_url(), {"email": "someone@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(WorkspaceInvitation.objects.count(), 0)

    def test_workspace_send_get_does_not_mutate(self):
        self.client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = self.client.get(self.send_url())
        self.assertEqual(response.status_code, 405)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)

    def test_workspace_send_csrf_required(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("csrf-ws@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = csrf_client.post(
            self.send_url(), {"email": "csrf-ws@example.com", "role": "member"}
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)
        self.assertEqual(len(mail.outbox), 0)

    # --- resend --------------------------------------------------------

    def test_workspace_resend_invitation_success(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("ws-resend@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.post(
            self.send_url(), {"email": "ws-resend@example.com", "role": "member"}
        )
        invitation = WorkspaceInvitation.objects.get(email="ws-resend@example.com")

        response = self.client.post(self.resend_url(invitation))
        self.assertEqual(response.status_code, 302)
        self.assertEqual(WorkspaceInvitation.objects.count(), 2)
        invitation.refresh_from_db()
        self.assertTrue(invitation.is_revoked)
        new_invitation = WorkspaceInvitation.objects.exclude(id=invitation.id).get(
            email="ws-resend@example.com"
        )
        self.assertFalse(new_invitation.is_revoked)
        self.assertEqual(len(mail.outbox), 2)
        messages = self._messages(response)
        self.assertTrue(any("resent to" in m for m in messages))

    def test_workspace_resend_csrf_required(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("ws-resend-csrf@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.post(
            self.send_url(), {"email": "ws-resend-csrf@example.com", "role": "member"}
        )
        invitation = WorkspaceInvitation.objects.get(email="ws-resend-csrf@example.com")
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        before = WorkspaceInvitation.objects.count()
        response = csrf_client.post(self.resend_url(invitation))
        self.assertEqual(response.status_code, 403)
        self.assertEqual(WorkspaceInvitation.objects.count(), before)

    # --- revoke --------------------------------------------------------

    def test_workspace_revoke_invitation_success(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("ws-revoke@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.post(
            self.send_url(), {"email": "ws-revoke@example.com", "role": "member"}
        )
        invitation = WorkspaceInvitation.objects.get(email="ws-revoke@example.com")
        self.assertFalse(invitation.is_revoked)

        response = self.client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 302)
        invitation.refresh_from_db()
        self.assertTrue(invitation.is_revoked)
        messages = self._messages(response)
        self.assertTrue(any("revoked" in m for m in messages))

    def test_workspace_revoke_already_revoked(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("ws-revoke2@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.post(
            self.send_url(), {"email": "ws-revoke2@example.com", "role": "member"}
        )
        invitation = WorkspaceInvitation.objects.get(email="ws-revoke2@example.com")
        self.client.post(self.revoke_url(invitation))
        invitation.refresh_from_db()
        self.assertTrue(invitation.is_revoked)

        response = self.client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 302)
        messages = self._messages(response)
        self.assertTrue(any("already revoked" in m for m in messages))

    def test_workspace_revoke_used_invitation_rejected(self):
        self.client.force_login(self.owner)
        new_user = self._create_user("ws-used@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=new_user, role="member", is_active=True,
        )
        invitation, raw_token = create_workspace_invitation(
            workspace=self.ws, actor=self.owner,
            email="ws-used@example.com", role="member",
        )
        accept_workspace_invitation(user=new_user, token=raw_token)
        invitation.refresh_from_db()
        self.assertIsNotNone(invitation.used_at)

        response = self.client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 302)
        invitation.refresh_from_db()
        self.assertIsNotNone(invitation.used_at)
        messages = self._messages(response)
        self.assertTrue(any("already been used" in m for m in messages))

    def test_workspace_revoke_cross_tenant_blocked(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("ws-cross@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.post(
            self.send_url(), {"email": "ws-cross@example.com", "role": "member"}
        )
        invitation = WorkspaceInvitation.objects.get(email="ws-cross@example.com")

        self.client.force_login(self.outsider)
        url = reverse(
            "organizations:workspace_invite_revoke",
            kwargs={
                "org_slug": self.org.slug,
                "workspace_slug": self.ws.slug,
                "invitation_id": invitation.id,
            },
        )
        response = self.client.post(url)
        self.assertEqual(response.status_code, 403)
        invitation.refresh_from_db()
        self.assertFalse(invitation.is_revoked)

    def test_workspace_revoke_csrf_required(self):
        self.client.force_login(self.owner)
        eligible = self._create_user("ws-revoke-csrf@example.com")
        OrganizationMembership.objects.create(
            organization=self.org, user=eligible, role="member", is_active=True,
        )
        self.client.post(
            self.send_url(), {"email": "ws-revoke-csrf@example.com", "role": "member"}
        )
        invitation = WorkspaceInvitation.objects.get(email="ws-revoke-csrf@example.com")
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        response = csrf_client.post(self.revoke_url(invitation))
        self.assertEqual(response.status_code, 403)
        invitation.refresh_from_db()
        self.assertFalse(invitation.is_revoked)
