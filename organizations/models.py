from django.conf import settings
from django.db import models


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
