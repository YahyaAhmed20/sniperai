"""
Tests for the invitation system (backend and service layer only).

Covers:
  - Organization invitation creation, acceptance, revocation, resend.
  - Workspace invitation creation, acceptance, revocation, resend.
  - Permission boundaries and tenant isolation.
  - Valid, expired, revoked, reused, wrong-email acceptance.
  - Duplicate invitations and existing memberships.
  - CSRF-style authorization (service-layer permission checks).
"""

from django.test import TestCase, Client, RequestFactory
from django.utils import timezone
from django.core import mail
from django.core.exceptions import ValidationError, PermissionDenied
from django.conf import settings
from django.urls import reverse
import threading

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
    create_organization_invitation,
    accept_organization_invitation,
    revoke_organization_invitation,
    resend_organization_invitation,
    create_workspace_invitation,
    accept_workspace_invitation,
    revoke_workspace_invitation,
    resend_workspace_invitation,
    OrganizationMembershipError,
    WorkspaceMembershipError,
    can_manage_organization,
    can_manage_workspace_memberships,
)


class BaseInvitationTestCase(TestCase):
    """Helper to create users, organizations, workspaces, and memberships."""

    def setUp(self):
        # Owner user
        self.owner = User.objects.create_user(
            email="owner@example.com",
            password="TestPass123!",
        )
        self.owner.is_active = True
        self.owner.is_verified = True
        self.owner.save()

        # Admin user (org admin)
        self.org_admin = User.objects.create_user(
            email="orgadmin@example.com",
            password="TestPass123!",
        )
        self.org_admin.is_active = True
        self.org_admin.is_verified = True
        self.org_admin.save()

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

        # Outsider (no membership in org)
        self.outsider = User.objects.create_user(
            email="outsider@example.com",
            password="TestPass123!",
        )
        self.outsider.is_active = True
        self.outsider.is_verified = True
        self.outsider.save()

        # Organization
        self.org = Organization.objects.create(
            owner=self.owner,
            name="Test Org",
            slug="test-org",
        )

        # Organization memberships
        OrganizationMembership.objects.create(
            organization=self.org,
            user=self.org_admin,
            role="admin",
            is_active=True,
        )
        OrganizationMembership.objects.create(
            organization=self.org,
            user=self.member,
            role="member",
            is_active=True,
        )
        OrganizationMembership.objects.create(
            organization=self.org,
            user=self.viewer,
            role="viewer",
            is_active=True,
        )

        # Workspace
        self.ws = Workspace.objects.create(
            organization=self.org,
            created_by=self.owner,
            name="Test Workspace",
            slug="test-ws",
        )

        # Workspace memberships
        WorkspaceMembership.objects.create(
            workspace=self.ws,
            user=self.owner,
            role="admin",
            is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws,
            user=self.org_admin,
            role="admin",
            is_active=True,
        )
        WorkspaceMembership.objects.create(
            workspace=self.ws,
            user=self.member,
            role="member",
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


class OrganizationInvitationTests(BaseInvitationTestCase):
    """Tests for organization invitation creation and acceptance."""

    def test_owner_can_create_organization_invitation(self):
        new_user = User.objects.create_user(
            email="newuser@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="newuser@example.com",
            role="member",
        )
        self.assertIsNotNone(inv)
        self.assertEqual(inv.email, "newuser@example.com")
        self.assertEqual(inv.role, "member")
        self.assertEqual(inv.invited_by, self.owner)
        self.assertFalse(inv.is_revoked)
        self.assertIsNone(inv.used_at)
        self.assertIsNotNone(token)

    def test_org_admin_can_create_organization_invitation(self):
        new_user = User.objects.create_user(
            email="newuser@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.org_admin,
            email="newuser@example.com",
            role="viewer",
        )
        self.assertIsNotNone(inv)
        self.assertEqual(inv.role, "viewer")

    def test_member_cannot_create_organization_invitation(self):
        new_user = User.objects.create_user(
            email="newuser@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        with self.assertRaises(PermissionDenied):
            create_organization_invitation(
                organization=self.org,
                actor=self.member,
                email="newuser@example.com",
                role="member",
            )

    def test_outsider_cannot_create_organization_invitation(self):
        new_user = User.objects.create_user(
            email="newuser@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        with self.assertRaises(PermissionDenied):
            create_organization_invitation(
                organization=self.org,
                actor=self.outsider,
                email="newuser@example.com",
                role="member",
            )

    def test_duplicate_active_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="dup@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="dup@example.com",
            role="member",
        )
        with self.assertRaises(OrganizationMembershipError):
            create_organization_invitation(
                organization=self.org,
                actor=self.owner,
                email="dup@example.com",
                role="admin",
            )

    def test_existing_member_cannot_be_invited(self):
        with self.assertRaises(OrganizationMembershipError):
            create_organization_invitation(
                organization=self.org,
                actor=self.owner,
                email=self.member.email,
                role="member",
            )

    def test_nonexistent_user_cannot_be_invited(self):
        with self.assertRaises(ValidationError):
            create_organization_invitation(
                organization=self.org,
                actor=self.owner,
                email="nonexistent@example.com",
                role="member",
            )

    def test_valid_acceptance_creates_membership(self):
        new_user = User.objects.create_user(
            email="newuser@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="newuser@example.com",
            role="admin",
        )
        membership = accept_organization_invitation(user=new_user, token=token)
        self.assertEqual(membership.role, "admin")
        self.assertTrue(membership.is_active)
        inv.refresh_from_db()
        self.assertIsNotNone(inv.used_at)

    def test_expired_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="expired@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="expired@example.com",
            role="member",
        )
        inv.expires_at = timezone.now() - timezone.timedelta(hours=1)
        inv.save()
        new_user = User.objects.get(email="expired@example.com")
        with self.assertRaises(OrganizationMembershipError):
            accept_organization_invitation(user=new_user, token=token)

    def test_revoked_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="revoked@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="revoked@example.com",
            role="member",
        )
        revoke_organization_invitation(
            organization=self.org,
            actor=self.owner,
            invitation_id=inv.id,
        )
        new_user = User.objects.get(email="revoked@example.com")
        with self.assertRaises(OrganizationMembershipError):
            accept_organization_invitation(user=new_user, token=token)

    def test_used_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="used@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="used@example.com",
            role="member",
        )
        new_user = User.objects.get(email="used@example.com")
        accept_organization_invitation(user=new_user, token=token)
        with self.assertRaises(OrganizationMembershipError):
            accept_organization_invitation(user=new_user, token=token)

    def test_wrong_email_rejected(self):
        new_user = User.objects.create_user(
            email="right@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="right@example.com",
            role="member",
        )
        # Wrong email: owner's email doesn't match the invitation email
        with self.assertRaises(OrganizationMembershipError):
            accept_organization_invitation(user=self.owner, token=token)

    def test_invalid_token_format(self):
        new_user = User.objects.get(email=self.member.email)
        with self.assertRaises(OrganizationMembershipError):
            accept_organization_invitation(user=new_user, token="invalid-token")

    def test_revoke_invitation(self):
        new_user = User.objects.create_user(
            email="torevoke@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="torevoke@example.com",
            role="member",
        )
        revoked = revoke_organization_invitation(
            organization=self.org,
            actor=self.owner,
            invitation_id=inv.id,
        )
        self.assertTrue(revoked.is_revoked)

    def test_resend_invitation(self):
        new_user = User.objects.create_user(
            email="resend@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="resend@example.com",
            role="member",
        )
        new_inv, new_token = resend_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="resend@example.com",
        )
        inv.refresh_from_db()
        self.assertNotEqual(inv.id, new_inv.id)
        self.assertTrue(inv.is_revoked)
        self.assertFalse(new_inv.is_revoked)
        self.assertNotEqual(token, new_token)

    def test_invalid_token_format(self):
        new_user = User.objects.get(email=self.member.email)
        with self.assertRaises(OrganizationMembershipError):
            accept_organization_invitation(user=new_user, token="not-a-valid-token")


class WorkspaceInvitationTests(BaseInvitationTestCase):
    """Tests for workspace invitation creation and acceptance."""

    def test_owner_can_create_workspace_invitation(self):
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="wsnew@example.com",
            role="admin",
        )
        self.assertIsNotNone(inv)
        self.assertEqual(inv.email, "wsnew@example.com")
        self.assertEqual(inv.role, "admin")

    def test_org_admin_can_create_workspace_invitation(self):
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.org_admin,
            email="wsnew@example.com",
            role="member",
        )
        self.assertIsNotNone(inv)

    def test_workspace_admin_can_create_workspace_invitation(self):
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.org_admin,
            email="wsnew@example.com",
            role="member",
        )
        self.assertIsNotNone(inv)

    def test_member_cannot_create_workspace_invitation(self):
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

        with self.assertRaises(PermissionDenied):
            create_workspace_invitation(
                workspace=self.ws,
                actor=self.member,
                email="wsnew@example.com",
                role="member",
            )

    def test_outsider_cannot_create_workspace_invitation(self):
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

        with self.assertRaises(PermissionDenied):
            create_workspace_invitation(
                workspace=self.ws,
                actor=self.outsider,
                email="wsnew@example.com",
                role="member",
            )

    def test_invitee_must_have_org_membership(self):
        # User has no org membership at all
        no_org_user = User.objects.create_user(
            email="noorg@example.com",
            password="TestPass123!",
        )
        no_org_user.is_active = True
        no_org_user.is_verified = True
        no_org_user.save()
        with self.assertRaises(WorkspaceMembershipError):
            create_workspace_invitation(
                workspace=self.ws,
                actor=self.owner,
                email="noorg@example.com",
                role="member",
            )

    def test_duplicate_workspace_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="wsdup@example.com",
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

        create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="wsdup@example.com",
            role="member",
        )
        with self.assertRaises(WorkspaceMembershipError):
            create_workspace_invitation(
                workspace=self.ws,
                actor=self.owner,
                email="wsdup@example.com",
                role="admin",
            )

    def test_existing_workspace_member_cannot_be_invited(self):
        with self.assertRaises(WorkspaceMembershipError):
            create_workspace_invitation(
                workspace=self.ws,
                actor=self.owner,
                email=self.member.email,
                role="member",
            )

    def test_valid_workspace_acceptance_creates_membership(self):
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="wsnew@example.com",
            role="member",
        )
        new_user = User.objects.get(email="wsnew@example.com")
        membership = accept_workspace_invitation(user=new_user, token=token)
        self.assertEqual(membership.role, "member")
        self.assertTrue(membership.is_active)

    def test_expired_workspace_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="ws-expired@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-expired@example.com",
            role="member",
        )
        inv.expires_at = timezone.now() - timezone.timedelta(hours=1)
        inv.save()
        new_user = User.objects.get(email="ws-expired@example.com")
        with self.assertRaises(WorkspaceMembershipError):
            accept_workspace_invitation(user=new_user, token=token)

    def test_revoked_workspace_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="ws-revoked@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-revoked@example.com",
            role="member",
        )
        revoke_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            invitation_id=inv.id,
        )
        new_user = User.objects.get(email="ws-revoked@example.com")
        with self.assertRaises(WorkspaceMembershipError):
            accept_workspace_invitation(user=new_user, token=token)

    def test_wrong_email_workspace_invitation_rejected(self):
        new_user = User.objects.create_user(
            email="ws-right@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-right@example.com",
            role="member",
        )
        wrong_user = User.objects.get(email=self.owner.email)
        with self.assertRaises(WorkspaceMembershipError):
            accept_workspace_invitation(user=wrong_user, token=token)

    def test_cross_tenant_workspace_invitation_blocked(self):
        new_user = User.objects.create_user(
            email="cross@example.com",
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

        # Owner of other org cannot invite to this workspace
        with self.assertRaises(PermissionDenied):
            create_workspace_invitation(
                workspace=self.ws,
                actor=self.outsider,
                email="cross@example.com",
                role="member",
            )

    def test_csrf_protection_is_service_layer(self):
        """CSRF is enforced at the view layer; service layer enforces
        authorization via PermissionDenied. This test documents that
        service functions raise PermissionDenied for unauthorized actors."""
        new_user = User.objects.create_user(
            email="newuser@example.com",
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

        with self.assertRaises(PermissionDenied):
            create_organization_invitation(
                organization=self.org,
                actor=self.viewer,
                email="newuser@example.com",
                role="member",
            )
        with self.assertRaises(PermissionDenied):
            create_workspace_invitation(
                workspace=self.ws,
                actor=self.viewer,
                email="newuser@example.com",
                role="member",
            )

    def test_revoke_workspace_invitation(self):
        new_user = User.objects.create_user(
            email="ws-torevoke@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-torevoke@example.com",
            role="member",
        )
        revoked = revoke_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            invitation_id=inv.id,
        )
        self.assertTrue(revoked.is_revoked)

    def test_resend_workspace_invitation(self):
        new_user = User.objects.create_user(
            email="ws-resend@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-resend@example.com",
            role="member",
        )
        new_inv, new_token = resend_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-resend@example.com",
        )
        inv.refresh_from_db()
        self.assertNotEqual(inv.id, new_inv.id)
        self.assertTrue(inv.is_revoked)
        self.assertFalse(new_inv.is_revoked)
        self.assertNotEqual(token, new_token)


class OrganizationInvitationEmailTests(BaseInvitationTestCase):
    """Tests for organization invitation email delivery."""

    def setUp(self):
        super().setUp()
        # Use Django's in-memory email backend for testing
        from django.core import mail
        mail.outbox = []

    def test_invitation_email_sent_on_create(self):
        """Invitation email is sent when creating with request."""
        new_user = User.objects.create_user(
            email="newuser@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        from django.test import RequestFactory
        factory = RequestFactory()
        request = factory.get("/fake-url")
        request.META["SERVER_NAME"] = "testserver"
        request.META["SERVER_PORT"] = "80"

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="newuser@example.com",
            role="member",
            request=request,
        )

        # Email should have been sent
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["newuser@example.com"])
        self.assertIn("Invitation to join organization", mail.outbox[0].subject)
        # Raw token should be in the email body (in the invite URL)
        self.assertIn(token, mail.outbox[0].body)
        self.assertIn(token, mail.outbox[0].alternatives[0][0])

    def test_resend_invalidates_old_token(self):
        """Resending invalidates the old token and sends a new one."""
        new_user = User.objects.create_user(
            email="resend@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        from django.test import RequestFactory
        factory = RequestFactory()
        request = factory.get("/fake-url")
        request.META["SERVER_NAME"] = "testserver"
        request.META["SERVER_PORT"] = "80"

        inv, old_token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="resend@example.com",
            role="member",
            request=request,
        )

        # First email sent
        self.assertEqual(len(mail.outbox), 1)
        self.assertIn(old_token, mail.outbox[0].body)

        # Resend
        new_inv, new_token = resend_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="resend@example.com",
            request=request,
        )

        # Second email sent
        self.assertEqual(len(mail.outbox), 2)
        self.assertIn(new_token, mail.outbox[1].body)

        # Old token should no longer work (invitation revoked)
        inv.refresh_from_db()
        self.assertTrue(inv.is_revoked)
        new_user = User.objects.get(email="resend@example.com")
        with self.assertRaises(OrganizationMembershipError):
            accept_organization_invitation(user=new_user, token=old_token)

    def test_acceptance_is_atomic(self):
        """Acceptance is atomic: membership created and invitation marked used together."""
        new_user = User.objects.create_user(
            email="atomic@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="atomic@example.com",
            role="member",
        )

        # Before acceptance: no membership, invitation not used
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, is_active=True
            ).exists()
        )
        self.assertIsNone(inv.used_at)

        # Accept
        membership = accept_organization_invitation(user=new_user, token=token)

        # After acceptance: membership created AND invitation marked used
        inv.refresh_from_db()
        self.assertIsNotNone(inv.used_at)
        self.assertEqual(membership.role, "member")
        self.assertTrue(membership.is_active)

    def test_duplicate_historical_invitations_allowed(self):
        """Expired/revoked invitations don't block new invitations for same email."""
        new_user = User.objects.create_user(
            email="dup-hist@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        # Create and revoke an invitation
        inv1, _ = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="dup-hist@example.com",
            role="member",
        )
        revoke_organization_invitation(
            organization=self.org,
            actor=self.owner,
            invitation_id=inv1.id,
        )

        # Create another invitation for same email - should work
        inv2, _ = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="dup-hist@example.com",
            role="admin",
        )
        self.assertNotEqual(inv1.id, inv2.id)
        self.assertEqual(inv2.role, "admin")

    def test_expired_invitation_can_be_reinvited(self):
        """Expired invitation can be replaced with a new one."""
        new_user = User.objects.create_user(
            email="expire-reinvite@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, _ = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="expire-reinvite@example.com",
            role="member",
        )
        inv.expires_at = timezone.now() - timezone.timedelta(hours=1)
        inv.save()

        # Create new invitation for same email - should work (expired one auto-revoked)
        new_inv, _ = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="expire-reinvite@example.com",
            role="admin",
        )
        self.assertNotEqual(inv.id, new_inv.id)
        self.assertEqual(new_inv.role, "admin")


class WorkspaceInvitationEmailTests(BaseInvitationTestCase):
    """Tests for workspace invitation email delivery."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

    def test_workspace_invitation_email_sent_on_create(self):
        """Workspace invitation email is sent when creating with request."""
        new_user = User.objects.create_user(
            email="ws-new@example.com",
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

        from django.test import RequestFactory
        factory = RequestFactory()
        request = factory.get("/fake-url")
        request.META["SERVER_NAME"] = "testserver"
        request.META["SERVER_PORT"] = "80"

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-new@example.com",
            role="member",
            request=request,
        )

        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["ws-new@example.com"])
        self.assertIn("Invitation to join workspace", mail.outbox[0].subject)
        self.assertIn(token, mail.outbox[0].body)

    def test_workspace_resend_invalidates_old_token(self):
        """Workspace resend invalidates old token and sends new one."""
        new_user = User.objects.create_user(
            email="ws-resend@example.com",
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

        from django.test import RequestFactory
        factory = RequestFactory()
        request = factory.get("/fake-url")
        request.META["SERVER_NAME"] = "testserver"
        request.META["SERVER_PORT"] = "80"

        inv, old_token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-resend@example.com",
            role="member",
            request=request,
        )

        self.assertEqual(len(mail.outbox), 1)
        self.assertIn(old_token, mail.outbox[0].body)

        new_inv, new_token = resend_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-resend@example.com",
            request=request,
        )

        self.assertEqual(len(mail.outbox), 2)
        self.assertIn(new_token, mail.outbox[1].body)

        inv.refresh_from_db()
        self.assertTrue(inv.is_revoked)
        new_user = User.objects.get(email="ws-resend@example.com")
        with self.assertRaises(WorkspaceMembershipError):
            accept_workspace_invitation(user=new_user, token=old_token)


# =====================================================================
# Invitation acceptance view tests
# =====================================================================


class OrganizationInvitationAcceptanceViewTests(BaseInvitationTestCase):
    """Tests for the organization invitation acceptance view."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

    def test_valid_acceptance_via_view(self):
        """Authenticated user can accept an invitation via POST."""
        new_user = User.objects.create_user(
            email="accept-org@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="accept-org@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.post(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)  # redirect to dashboard

        new_user.refresh_from_db()
        inv.refresh_from_db()
        self.assertTrue(new_user.is_active)
        self.assertTrue(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, is_active=True
            ).exists()
        )
        self.assertIsNotNone(inv.used_at)

    def test_wrong_email_acceptance_rejected_via_view(self):
        """Accepting an invitation with a mismatched email is rejected."""
        new_user = User.objects.create_user(
            email="right@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="right@example.com",
            role="member",
        )

        self.client.force_login(self.owner)  # owner's email != right@example.com
        response = self.client.post(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)  # redirect with error

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=self.org, user=self.owner, is_active=True
            ).exists()
        )

    def test_unauthenticated_acceptance_rejected(self):
        """Unauthenticated users cannot accept invitations."""
        new_user = User.objects.create_user(
            email="noauth@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="noauth@example.com",
            role="member",
        )

        response = self.client.post(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)  # redirect to login

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

    def test_get_does_not_consume_invitation(self):
        """GET confirmation page does not consume invitation."""
        new_user = User.objects.create_user(
            email="gettest@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="gettest@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        # GET shows confirmation page (200), does not consume invitation
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Accept Invitation")

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, is_active=True
            ).exists()
        )

    def test_csrf_required_for_acceptance(self):
        """POST without CSRF token is rejected."""
        new_user = User.objects.create_user(
            email="csrf@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="csrf@example.com",
            role="member",
        )

        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(new_user)
        response = csrf_client.post(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 403)

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)


class WorkspaceInvitationAcceptanceViewTests(BaseInvitationTestCase):
    """Tests for the workspace invitation acceptance view."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

    def test_valid_workspace_acceptance_via_view(self):
        """Authenticated user can accept a workspace invitation via POST."""
        new_user = User.objects.create_user(
            email="ws-accept@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-accept@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.post(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)

        new_user.refresh_from_db()
        inv.refresh_from_db()
        self.assertTrue(
            WorkspaceMembership.objects.filter(
                workspace=self.ws, user=new_user, is_active=True
            ).exists()
        )
        self.assertIsNotNone(inv.used_at)

    def test_workspace_wrong_email_acceptance_rejected_via_view(self):
        """Accepting a workspace invitation with mismatched email is rejected."""
        new_user = User.objects.create_user(
            email="ws-right@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-right@example.com",
            role="member",
        )

        self.client.force_login(self.owner)
        response = self.client.post(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

    def test_workspace_get_does_not_consume_invitation(self):
        """GET confirmation page does not consume workspace invitation."""
        new_user = User.objects.create_user(
            email="ws-get@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-get@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        # GET shows confirmation page (200), does not consume invitation
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Accept Invitation")

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)
        self.assertFalse(
            WorkspaceMembership.objects.filter(
                workspace=self.ws, user=new_user, is_active=True
            ).exists()
        )

    def test_workspace_csrf_required_for_acceptance(self):
        """POST without CSRF token is rejected for workspace acceptance."""
        new_user = User.objects.create_user(
            email="ws-csrf@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-csrf@example.com",
            role="member",
        )

        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(new_user)
        response = csrf_client.post(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 403)

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)


# =====================================================================
# Transaction rollback tests
# =====================================================================


class AcceptanceTransactionTests(BaseInvitationTestCase):
    """Tests proving transaction rollback on acceptance failure."""

    def test_acceptance_rolls_back_on_membership_creation_failure(self):
        """If membership creation fails, the entire acceptance rolls back."""
        new_user = User.objects.create_user(
            email="rollback@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="rollback@example.com",
            role="member",
        )

        # Simulate a failure during membership creation
        from unittest.mock import patch

        with patch.object(
            OrganizationMembership.objects,
            "create",
            side_effect=Exception("Simulated DB failure"),
        ):
            with self.assertRaises(Exception):
                accept_organization_invitation(user=new_user, token=token)

        # Invitation should NOT be marked as used
        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

        # No membership should exist
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, is_active=True
            ).exists()
        )

    def test_acceptance_rolls_back_on_mark_used_failure(self):
        """If marking the invitation used fails, membership creation rolls back."""
        new_user = User.objects.create_user(
            email="rollback2@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="rollback2@example.com",
            role="member",
        )

        from unittest.mock import patch

        # Patch the save method on the invitation to fail
        with patch.object(
            OrganizationInvitation,
            "save",
            side_effect=Exception("Simulated DB failure on save"),
        ):
            with self.assertRaises(Exception):
                accept_organization_invitation(user=new_user, token=token)

        # Invitation should NOT be marked as used
        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

        # No membership should exist
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, is_active=True
            ).exists()
        )

    def test_concurrent_acceptance_race_condition(self):
        """Two concurrent acceptances of the same invitation: only one succeeds.

        Note: SQLite does not implement row-level locking (SELECT FOR UPDATE is
        a no-op), so this test may not deterministically demonstrate race
        protection on SQLite. On PostgreSQL with row-level locking, only one
        thread should succeed. This test verifies that at most one membership
        is created and the invitation is marked used at most once.
        """
        import threading

        new_user = User.objects.create_user(
            email="race@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="race@example.com",
            role="member",
        )

        results = []
        errors = []

        def accept_invite():
            try:
                accept_organization_invitation(user=new_user, token=token)
                results.append("success")
            except OrganizationMembershipError as e:
                errors.append(str(e))
            except Exception as e:
                errors.append(f"Unexpected: {e}")

        threads = [threading.Thread(target=accept_invite) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # At most one membership should exist regardless of DB backend
        membership_count = OrganizationMembership.objects.filter(
            organization=self.org, user=new_user, is_active=True
        ).count()
        self.assertLessEqual(membership_count, 1)

        # Invitation should be used at most once
        inv.refresh_from_db()
        # used_at should be set if any acceptance succeeded
        if results:
            self.assertIsNotNone(inv.used_at)


# =====================================================================
# Invitation acceptance view - GET confirmation page tests
# =====================================================================


class OrganizationInvitationAcceptanceViewGETTests(BaseInvitationTestCase):
    """Tests for GET confirmation page of organization invitation."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

    def test_get_shows_confirmation_page(self):
        """GET shows confirmation page without consuming invitation."""
        new_user = User.objects.create_user(
            email="gettest2@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="gettest2@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Accept Invitation")
        self.assertContains(response, organization.name if False else self.org.name)

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

    def test_get_wrong_email_shows_no_organization_details(self):
        """Wrong email on GET confirmation page shows no org details."""
        new_user = User.objects.create_user(
            email="right@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="right@example.com",
            role="member",
        )

        self.client.force_login(self.owner)  # owner's email != right@example.com
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)  # redirect to dashboard

    def test_get_unauthenticated_redirects_to_login(self):
        """Unauthenticated user redirected to login on GET confirmation page."""
        new_user = User.objects.create_user(
            email="noauth-get@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="noauth-get@example.com",
            role="member",
        )

        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_get_expired_invitation_shows_error(self):
        """Expired invitation on GET shows error and does not consume."""
        new_user = User.objects.create_user(
            email="exp-get@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="exp-get@example.com",
            role="member",
        )
        inv.expires_at = timezone.now() - timezone.timedelta(hours=1)
        inv.save()

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)  # redirect with error

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

    def test_get_revoked_invitation_shows_error(self):
        """Revoked invitation on GET shows error."""
        new_user = User.objects.create_user(
            email="rev-get@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="rev-get@example.com",
            role="member",
        )
        revoke_organization_invitation(
            organization=self.org,
            actor=self.owner,
            invitation_id=inv.id,
        )

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)

        inv.refresh_from_db()
        self.assertTrue(inv.is_revoked)

    def test_get_used_invitation_shows_error(self):
        """Used invitation on GET shows error."""
        new_user = User.objects.create_user(
            email="used-get@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="used-get@example.com",
            role="member",
        )
        accept_organization_invitation(user=new_user, token=token)

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)

        inv.refresh_from_db()
        self.assertIsNotNone(inv.used_at)


class WorkspaceInvitationAcceptanceViewGETTests(BaseInvitationTestCase):
    """Tests for GET confirmation page of workspace invitation."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

    def test_workspace_get_shows_confirmation_page(self):
        """GET workspace confirmation page does not consume invitation."""
        new_user = User.objects.create_user(
            email="ws-get2@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-get2@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Accept Invitation")

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

    def test_workspace_get_wrong_email_rejected(self):
        """Wrong email on workspace GET confirmation page is rejected."""
        new_user = User.objects.create_user(
            email="ws-right-get@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-right-get@example.com",
            role="member",
        )

        self.client.force_login(self.owner)
        response = self.client.get(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)

    def test_workspace_get_unauthenticated_redirects_to_login(self):
        """Unauthenticated user redirected to login on workspace GET."""
        new_user = User.objects.create_user(
            email="ws-noauth-get@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-noauth-get@example.com",
            role="member",
        )

        response = self.client.get(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_workspace_post_csrf_required(self):
        """POST without CSRF token is rejected for workspace acceptance."""
        new_user = User.objects.create_user(
            email="ws-csrf-post@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-csrf-post@example.com",
            role="member",
        )

        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(new_user)
        response = csrf_client.post(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 403)

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)


# =====================================================================
# Host header security tests
# =====================================================================


class InvitationEmailHostHeaderTests(BaseInvitationTestCase):
    """Tests that email invitation links are not affected by arbitrary Host headers."""

    def test_email_link_uses_configured_base_url_not_host_header(self):
        """Email invitation link uses APP_BASE_URL, not the request Host header."""
        new_user = User.objects.create_user(
            email="hosttest@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        from django.test import RequestFactory
        factory = RequestFactory()
        # Simulate a request with a malicious Host header
        request = factory.get("/fake-url")
        request.META["SERVER_NAME"] = "evil-attacker.com"
        request.META["SERVER_PORT"] = "443"
        request.META["HTTP_HOST"] = "evil-attacker.com"

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="hosttest@example.com",
            role="member",
            request=request,
        )

        self.assertEqual(len(mail.outbox), 1)
        email_body = mail.outbox[0].body

        # The invite URL should NOT contain the evil host
        self.assertNotIn("evil-attacker.com", email_body)
        # The invite URL should contain the configured APP_BASE_URL host
        self.assertIn(settings.APP_BASE_URL or "testserver", email_body)

    def test_app_base_url_invalid_url_rejected(self):
        """Invalid APP_BASE_URL (no scheme/host) raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("not-a-url")

    def test_app_base_url_wildcard_host_rejected(self):
        """Wildcard host in APP_BASE_URL raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("http://*.example.com")

    def test_app_base_url_valid_url_accepted(self):
        """Valid APP_BASE_URL is accepted without error."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("https://example.com")
        self.assertEqual(result, "https://example.com")

    def test_app_base_url_trailing_slash_stripped(self):
        """Trailing slash is stripped from APP_BASE_URL."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("https://example.com/")
        self.assertEqual(result, "https://example.com")

    def test_send_organization_invitation_with_empty_app_base_url(self):
        """Sending invitation with empty APP_BASE_URL raises before sending."""
        from django.core.exceptions import ImproperlyConfigured
        from django.test import override_settings
        from django.conf import settings

        new_user = User.objects.create_user(
            email="empty-base@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        with override_settings(APP_BASE_URL=""):
            factory = RequestFactory()
            request = factory.get("/fake-url")
            with self.assertRaises(ImproperlyConfigured):
                create_organization_invitation(
                    organization=self.org,
                    actor=self.owner,
                    email="empty-base@example.com",
                    role="member",
                    request=request,
                )


class OrganizationInvitationAcceptanceViewGETTests(BaseInvitationTestCase):
    """Tests for GET confirmation page of organization invitation."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

    def test_get_shows_confirmation_page_without_consuming(self):
        """GET shows confirmation page without consuming the invitation."""
        new_user = User.objects.create_user(
            email="get-org@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="get-org@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Accept Invitation")

        # Invitation should NOT be consumed on GET
        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=self.org, user=new_user, is_active=True
            ).exists()
        )

    def test_get_wrong_email_shows_no_organization_details(self):
        """Wrong email on GET shows error without org details."""
        new_user = User.objects.create_user(
            email="right@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="right@example.com",
            role="member",
        )

        self.client.force_login(self.owner)
        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, "/dashboard/")

    def test_get_unauthenticated_redirects_to_login(self):
        """Unauthenticated user redirected to login on GET."""
        new_user = User.objects.create_user(
            email="noauth-get@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="noauth-get@example.com",
            role="member",
        )

        response = self.client.get(
            reverse(
                "organizations:accept_organization_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)


class WorkspaceInvitationAcceptanceViewGETTests(BaseInvitationTestCase):
    """Tests for GET confirmation page of workspace invitation."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

    def test_workspace_get_shows_confirmation_page(self):
        """GET workspace confirmation page does not consume invitation."""
        new_user = User.objects.create_user(
            email="ws-get2@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-get2@example.com",
            role="member",
        )

        self.client.force_login(new_user)
        response = self.client.get(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Accept Invitation")

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)

    def test_workspace_get_wrong_email_rejected(self):
        """Wrong email on workspace GET shows error without details."""
        new_user = User.objects.create_user(
            email="ws-right@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-right@example.com",
            role="member",
        )

        self.client.force_login(self.owner)
        response = self.client.get(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)

    def test_workspace_get_unauthenticated_redirects_to_login(self):
        """Unauthenticated user redirected to login on workspace GET."""
        new_user = User.objects.create_user(
            email="ws-noauth-get@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-noauth-get@example.com",
            role="member",
        )

        response = self.client.get(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/accounts/login/", response.url)

    def test_workspace_post_csrf_required(self):
        """POST without CSRF token is rejected for workspace acceptance."""
        new_user = User.objects.create_user(
            email="ws-csrf-post@example.com",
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

        inv, token = create_workspace_invitation(
            workspace=self.ws,
            actor=self.owner,
            email="ws-csrf-post@example.com",
            role="member",
        )

        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(new_user)
        response = csrf_client.post(
            reverse(
                "organizations:accept_workspace_invitation",
                kwargs={"token": token},
            )
        )
        self.assertEqual(response.status_code, 403)

        inv.refresh_from_db()
        self.assertIsNone(inv.used_at)


class AppBaseUrlValidationTests(BaseInvitationTestCase):
    """Tests for APP_BASE_URL validation behavior during invitation sending."""

    def setUp(self):
        super().setUp()
        from django.core import mail
        mail.outbox = []

        self.new_user = User.objects.create_user(
            email="appbase@example.com",
            password="TestPass123!",
        )
        self.new_user.is_active = True
        self.new_user.is_verified = True
        self.new_user.save()

        self.request_factory = RequestFactory()

    def test_organization_invitation_with_empty_app_base_url(self):
        """Organization invitation fails when APP_BASE_URL is empty."""
        from django.core.exceptions import ImproperlyConfigured
        from django.test import override_settings
        from django.conf import settings as _s


        new_user = User.objects.create_user(
            email="empty-base@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        with override_settings(APP_BASE_URL=""):
            factory = RequestFactory()
            request = factory.get("/fake-url")
            with self.assertRaises(ImproperlyConfigured):
                create_organization_invitation(
                    organization=self.org,
                    actor=self.owner,
                    email="empty-base@example.com",
                    role="member",
                    request=request,
                )

        # mail.outbox must remain empty — no invitation email was sent
        self.assertEqual(len(mail.outbox), 0)

    def test_workspace_invitation_with_empty_app_base_url(self):
        """Workspace invitation fails when APP_BASE_URL is empty."""
        from django.core.exceptions import ImproperlyConfigured
        from django.test import override_settings

        OrganizationMembership.objects.create(
            organization=self.org,
            user=self.new_user,
            role="member",
            is_active=True,
        )

        with override_settings(APP_BASE_URL=""):
            with self.assertRaises(ImproperlyConfigured):
                create_workspace_invitation(
                    workspace=self.ws,
                    actor=self.owner,
                    email="appbase@example.com",
                    role="member",
                    request=self.request_factory.get("/fake-url"),
                )

        # mail.outbox must remain empty — no invitation email was sent
        self.assertEqual(len(mail.outbox), 0)

    def test_organization_invitation_with_invalid_app_base_url(self):
        """Organization invitation fails when APP_BASE_URL is invalid."""
        from django.core.exceptions import ImproperlyConfigured
        from django.test import override_settings

        new_user = User.objects.create_user(
            email="invalid-url@example.com",
            password="TestPass123!",
        )
        new_user.is_active = True
        new_user.is_verified = True
        new_user.save()

        with override_settings(APP_BASE_URL="not-a-url"):
            with self.assertRaises(ImproperlyConfigured):
                create_organization_invitation(
                    organization=self.org,
                    actor=self.owner,
                    email="invalid-url@example.com",
                    role="member",
                    request=self.request_factory.get("/fake-url"),
                )

        self.assertEqual(len(mail.outbox), 0)

    def test_workspace_invitation_with_invalid_app_base_url(self):
        """Workspace invitation fails when APP_BASE_URL is invalid."""
        from django.core.exceptions import ImproperlyConfigured
        from django.test import override_settings

        new_user = User.objects.create_user(
            email="invalid-url@example.com",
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

        with override_settings(APP_BASE_URL="not-a-url"):
            with self.assertRaises(ImproperlyConfigured):
                create_workspace_invitation(
                    workspace=self.ws,
                    actor=self.owner,
                    email="invalid-url@example.com",
                    role="member",
                    request=self.request_factory.get("/fake-url"),
                )

        self.assertEqual(len(mail.outbox), 0)

    def test_app_base_url_invalid_url_rejected(self):
        """Invalid APP_BASE_URL (no scheme/host) raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("not-a-url")

    def test_app_base_url_invalid_scheme_rejected(self):
        """Invalid scheme (ftp) raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("ftp://example.com")

    def test_app_base_url_invalid_hostname_rejected(self):
        """Invalid hostname (empty) raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("http://")

    def test_email_link_uses_app_base_url_not_host_header(self):
        """Email invitation link uses APP_BASE_URL, not the request Host header."""
        from django.test import RequestFactory

        factory = RequestFactory()
        # Simulate a request with a malicious Host header
        request = factory.get("/fake-url")
        request.META["SERVER_NAME"] = "evil-attacker.com"
        request.META["SERVER_PORT"] = "443"
        request.META["HTTP_HOST"] = "evil-attacker.com"

        inv, token = create_organization_invitation(
            organization=self.org,
            actor=self.owner,
            email="appbase@example.com",
            role="member",
            request=request,
        )

        self.assertEqual(len(mail.outbox), 1)
        email_body = mail.outbox[0].body

        # The invite URL should NOT contain the evil host
        self.assertNotIn("evil-attacker.com", email_body)
        # The invite URL should contain the configured APP_BASE_URL
        self.assertIn(settings.APP_BASE_URL, email_body)

    def test_app_base_url_invalid_hostname_empty_rejected(self):
        """URL with empty hostname raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("http://")

    def test_app_base_url_invalid_hostname_no_host_rejected(self):
        """URL with empty netloc raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("http://")

    def test_app_base_url_invalid_userinfo_rejected(self):
        """URL with userinfo (username:password@host) raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("https://user:pass@example.com")

    def test_app_base_url_invalid_userinfo_empty_rejected(self):
        """URL with empty userinfo delimiter (@) raises ImproperlyConfigured."""
        from django.core.exceptions import ImproperlyConfigured
        from project.settings import _validate_app_base_url

        with self.assertRaises(ImproperlyConfigured):
            _validate_app_base_url("https://@example.com")

    def test_app_base_url_valid_localhost(self):
        """Localhost URLs are accepted."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("http://localhost")
        self.assertEqual(result, "http://localhost")

    def test_app_base_url_valid_ip_address(self):
        """IP address URLs are accepted."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("https://127.0.0.1:8000")
        self.assertEqual(result, "https://127.0.0.1:8000")

    def test_app_base_url_valid_with_port(self):
        """URLs with valid port numbers are accepted."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("https://example.com:8443")
        self.assertEqual(result, "https://example.com:8443")

    def test_app_base_url_valid_with_trailing_slash(self):
        """Trailing slash is stripped from valid URLs."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("https://example.com/")
        self.assertEqual(result, "https://example.com")

    def test_app_base_url_valid_with_path(self):
        """URLs with path components are accepted."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("https://example.com/myapp")
        self.assertEqual(result, "https://example.com/myapp")

    def test_app_base_url_trailing_slash_and_path(self):
        """Trailing slash after path is stripped."""
        from project.settings import _validate_app_base_url

        result = _validate_app_base_url("https://example.com/myapp/")
        self.assertEqual(result, "https://example.com/myapp")
