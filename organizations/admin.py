from django.contrib import admin

from .models import Organization, Workspace, OrganizationMembership, WorkspaceMembership, OrganizationInvitation, WorkspaceInvitation


@admin.register(Organization)
class OrganizationAdmin(admin.ModelAdmin):
    list_display = ("name", "slug", "owner", "is_active", "created_at")
    list_filter = ("is_active", "created_at")
    search_fields = ("name", "slug", "owner__email")
    prepopulated_fields = {"slug": ("name",)}
    ordering = ("name",)


@admin.register(Workspace)
class WorkspaceAdmin(admin.ModelAdmin):
    list_display = ("name", "slug", "organization", "created_by", "is_active", "created_at")
    list_filter = ("is_active", "created_at", "organization")
    search_fields = ("name", "slug", "organization__name", "created_by__email")
    ordering = ("name",)


@admin.register(OrganizationMembership)
class OrganizationMembershipAdmin(admin.ModelAdmin):
    list_display = ("user", "organization", "role", "is_active", "joined_at")
    list_filter = ("role", "is_active", "organization", "joined_at")
    search_fields = ("user__email", "organization__name", "organization__slug")
    ordering = ("organization", "user")


@admin.register(WorkspaceMembership)
class WorkspaceMembershipAdmin(admin.ModelAdmin):
    list_display = ("user", "workspace", "role", "is_active", "joined_at")
    list_filter = ("role", "is_active", "workspace__organization", "workspace", "joined_at")
    search_fields = ("user__email", "workspace__name", "workspace__slug", "workspace__organization__name")
    ordering = ("workspace", "user")


@admin.register(OrganizationInvitation)
class OrganizationInvitationAdmin(admin.ModelAdmin):
    list_display = ("email", "organization", "role", "invited_by", "is_revoked", "used_at", "expires_at", "created_at")
    list_filter = ("role", "is_revoked", "organization", "created_at")
    search_fields = ("email", "organization__name", "organization__slug", "invited_by__email")
    ordering = ("-created_at",)
    readonly_fields = ("token_hash", "created_at", "used_at")


@admin.register(WorkspaceInvitation)
class WorkspaceInvitationAdmin(admin.ModelAdmin):
    list_display = ("email", "workspace", "role", "invited_by", "is_revoked", "used_at", "expires_at", "created_at")
    list_filter = ("role", "is_revoked", "workspace__organization", "workspace", "created_at")
    search_fields = ("email", "workspace__name", "workspace__slug", "invited_by__email")
    ordering = ("-created_at",)
    readonly_fields = ("token_hash", "created_at", "used_at")
