# Local migration for invitation models — DO NOT apply to production or Railway.
# Generated for Phase 2 Step 7 — Invitation System.

from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion
import django.utils.timezone


class Migration(migrations.Migration):

    dependencies = [
        ("organizations", "0003_organizationmembership_workspacemembership"),
        ("accounts", "0003_emailverificationtoken_organization_name"),
    ]

    operations = [
        migrations.CreateModel(
            name="OrganizationInvitation",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                (
                    "email",
                    models.EmailField(max_length=254, verbose_name="email address"),
                ),
                (
                    "role",
                    models.CharField(
                        choices=[("admin", "Admin"), ("member", "Member"), ("viewer", "Viewer")],
                        default="member",
                        max_length=20,
                    ),
                ),
                (
                    "token_hash",
                    models.CharField(max_length=64, unique=True),
                ),
                (
                    "created_at",
                    models.DateTimeField(auto_now_add=True),
                ),
                (
                    "expires_at",
                    models.DateTimeField(),
                ),
                (
                    "used_at",
                    models.DateTimeField(blank=True, default=None, null=True),
                ),
                (
                    "is_revoked",
                    models.BooleanField(default=False),
                ),
                (
                    "invited_by",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="sent_organization_invitations",
                        to=settings.AUTH_USER_MODEL,
                    ),
                ),
                (
                    "organization",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="invitations",
                        to="organizations.organization",
                    ),
                ),
            ],
            options={
                "ordering": ["-created_at"],
                "verbose_name": "organization invitation",
                "verbose_name_plural": "organization invitations",
                "constraints": [
                    models.UniqueConstraint(
                        condition=models.Q(
                            models.Q(is_revoked=False) & models.Q(used_at__isnull=True)
                        ),
                        fields=["organization", "email"],
                        name="unique_active_organization_invitation_per_email",
                    )
                ],
            },
        ),
        migrations.CreateModel(
            name="WorkspaceInvitation",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True,
                        primary_key=True,
                        serialize=False,
                        verbose_name="ID",
                    ),
                ),
                (
                    "email",
                    models.EmailField(max_length=254, verbose_name="email address"),
                ),
                (
                    "role",
                    models.CharField(
                        choices=[("admin", "Admin"), ("member", "Member"), ("viewer", "Viewer")],
                        default="member",
                        max_length=20,
                    ),
                ),
                (
                    "token_hash",
                    models.CharField(max_length=64, unique=True),
                ),
                (
                    "created_at",
                    models.DateTimeField(auto_now_add=True),
                ),
                (
                    "expires_at",
                    models.DateTimeField(),
                ),
                (
                    "used_at",
                    models.DateTimeField(blank=True, default=None, null=True),
                ),
                (
                    "is_revoked",
                    models.BooleanField(default=False),
                ),
                (
                    "invited_by",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="sent_workspace_invitations",
                        to=settings.AUTH_USER_MODEL,
                    ),
                ),
                (
                    "workspace",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="invitations",
                        to="organizations.workspace",
                    ),
                ),
            ],
            options={
                "ordering": ["-created_at"],
                "verbose_name": "workspace invitation",
                "verbose_name_plural": "workspace invitations",
                "constraints": [
                    models.UniqueConstraint(
                        condition=models.Q(
                            models.Q(is_revoked=False) & models.Q(used_at__isnull=True)
                        ),
                        fields=["workspace", "email"],
                        name="unique_active_workspace_invitation_per_email",
                    )
                ],
            },
        ),
    ]
