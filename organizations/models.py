from django.conf import settings
from django.db import models
from django.utils.text import slugify


class Organization(models.Model):
    name = models.CharField(max_length=255)
    slug = models.SlugField(max_length=255, unique=True)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="organizations_owned",
    )
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "organization"
        verbose_name_plural = "organizations"
        constraints = [
            models.UniqueConstraint(
                fields=["owner"],
                name="unique_organization_per_owner",
            )
        ]

    def __str__(self):
        return self.name


class Workspace(models.Model):
    organization = models.ForeignKey(
        "Organization",
        on_delete=models.CASCADE,
        related_name="workspaces",
    )
    name = models.CharField(max_length=255)
    slug = models.SlugField(max_length=255)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="workspaces_created",
    )
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "workspace"
        verbose_name_plural = "workspaces"
        constraints = [
            models.UniqueConstraint(
                fields=["organization", "slug"],
                name="unique_workspace_slug_per_organization",
            )
        ]

    def __str__(self):
        return f"{self.organization.slug} / {self.slug}"


MEMBERSHIP_ROLES = [
    ("admin", "Admin"),
    ("member", "Member"),
    ("viewer", "Viewer"),
]


class OrganizationMembership(models.Model):
    organization = models.ForeignKey(
        "Organization",
        on_delete=models.CASCADE,
        related_name="memberships",
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="organization_memberships",
    )
    role = models.CharField(max_length=20, choices=MEMBERSHIP_ROLES)
    is_active = models.BooleanField(default=True)
    joined_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["organization", "user"]
        verbose_name = "organization membership"
        verbose_name_plural = "organization memberships"
        constraints = [
            models.UniqueConstraint(
                fields=["organization", "user"],
                name="unique_organization_membership_per_user",
            )
        ]

    def __str__(self):
        return f"{self.user} @ {self.organization.slug} ({self.role})"


class WorkspaceMembership(models.Model):
    workspace = models.ForeignKey(
        "Workspace",
        on_delete=models.CASCADE,
        related_name="memberships",
    )
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="workspace_memberships",
    )
    role = models.CharField(max_length=20, choices=MEMBERSHIP_ROLES)
    is_active = models.BooleanField(default=True)
    joined_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["workspace", "user"]
        verbose_name = "workspace membership"
        verbose_name_plural = "workspace memberships"
        constraints = [
            models.UniqueConstraint(
                fields=["workspace", "user"],
                name="unique_workspace_membership_per_user",
            )
        ]

    def __str__(self):
        return f"{self.user} @ {self.workspace.organization.slug}/{self.workspace.slug} ({self.role})"

    def clean(self):
        from django.core.exceptions import ValidationError

        if not self.workspace_id or not self.user_id:
            return
        # The organization owner can be granted WorkspaceMembership without an
        # OrganizationMembership row. Everyone else needs an active one.
        if self.user_id == self.workspace.organization.owner_id:
            return
        has_org_membership = OrganizationMembership.objects.filter(
            organization=self.workspace.organization,
            user=self.user,
            is_active=True,
        ).exists()
        if not has_org_membership:
            raise ValidationError(
                "User must have an active OrganizationMembership in this workspace's organization."
            )


# =====================================================================
# Invitation models
# =====================================================================


class OrganizationInvitation(models.Model):
    """
    Invitation for a user to join an organization as a member.

    Tokens are cryptographically secure random strings stored as hashes.
    Invitations expire and can be revoked before acceptance.
    """

    INVITATION_ROLES = [
        ("admin", "Admin"),
        ("member", "Member"),
        ("viewer", "Viewer"),
    ]

    organization = models.ForeignKey(
        "Organization",
        on_delete=models.CASCADE,
        related_name="invitations",
    )
    email = models.EmailField("email address")
    role = models.CharField(max_length=20, choices=INVITATION_ROLES, default="member")
    token_hash = models.CharField(max_length=64, unique=True)
    invited_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="sent_organization_invitations",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()
    used_at = models.DateTimeField(null=True, blank=True, default=None)
    is_revoked = models.BooleanField(default=False)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "organization invitation"
        verbose_name_plural = "organization invitations"
        constraints = [
            models.UniqueConstraint(
                fields=["organization", "email"],
                name="unique_active_organization_invitation_per_email",
                condition=models.Q(is_revoked=False, used_at__isnull=True),
            ),
        ]

    def __str__(self):
        return f"Invitation for {self.email} to {self.organization.slug} ({self.role})"

    @property
    def is_expired(self):
        from django.utils import timezone

        return timezone.now() > self.expires_at

    @property
    def is_usable(self):
        return not self.is_revoked and self.used_at is None and not self.is_expired


class WorkspaceInvitation(models.Model):
    """
    Invitation for a user to join a workspace as a member.

    The invited user must already have an active OrganizationMembership in the
    workspace's organization (or be the organization owner) before the
    invitation can be accepted and converted to a WorkspaceMembership.
    """

    INVITATION_ROLES = [
        ("admin", "Admin"),
        ("member", "Member"),
        ("viewer", "Viewer"),
    ]

    workspace = models.ForeignKey(
        "Workspace",
        on_delete=models.CASCADE,
        related_name="invitations",
    )
    email = models.EmailField("email address")
    role = models.CharField(max_length=20, choices=INVITATION_ROLES, default="member")
    token_hash = models.CharField(max_length=64, unique=True)
    invited_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="sent_workspace_invitations",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()
    used_at = models.DateTimeField(null=True, blank=True, default=None)
    is_revoked = models.BooleanField(default=False)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "workspace invitation"
        verbose_name_plural = "workspace invitations"
        constraints = [
            models.UniqueConstraint(
                fields=["workspace", "email"],
                name="unique_active_workspace_invitation_per_email",
                condition=models.Q(is_revoked=False, used_at__isnull=True),
            ),
        ]

    def __str__(self):
        return f"Invitation for {self.email} to {self.workspace.organization.slug}/{self.workspace.slug} ({self.role})"

    @property
    def is_expired(self):
        from django.utils import timezone

        return timezone.now() > self.expires_at

    @property
    def is_usable(self):
        return not self.is_revoked and self.used_at is None and not self.is_expired
