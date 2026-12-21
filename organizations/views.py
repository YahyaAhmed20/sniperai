"""
Organization and Workspace management views.

All views enforce tenant isolation via the service layer:
  - get_authorized_organization / get_authorized_workspace
  - can_manage_organization / can_manage_workspace_metadata / can_access_workspace_content
"""

import logging
import hashlib
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError, PermissionDenied, ImproperlyConfigured
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils.translation import gettext_lazy as _
from django.views.decorators.http import require_POST

from organizations.models import (
    Organization,
    Workspace,
    OrganizationMembership,
    WorkspaceMembership,
    OrganizationInvitation,
    WorkspaceInvitation,
)
from organizations.services import (
    can_manage_organization,
    can_manage_workspace_metadata,
    can_access_workspace_content,
    can_manage_workspace_memberships,
    create_organization,
    create_workspace,
    update_organization,
    update_workspace,
    get_authorized_organization,
    get_authorized_workspace,
    role_level,
    workspace_content_queryset,
    add_organization_member,
    change_organization_membership_role,
    deactivate_organization_membership,
    reactivate_organization_membership,
    add_workspace_member,
    change_workspace_membership_role,
    deactivate_workspace_membership,
    reactivate_workspace_membership,
    accept_organization_invitation,
    accept_workspace_invitation,
    create_organization_invitation,
    revoke_organization_invitation,
    resend_organization_invitation,
    create_workspace_invitation,
    revoke_workspace_invitation,
    resend_workspace_invitation,
    _hash_invitation_token,
    OrganizationMembershipError,
    WorkspaceMembershipError,
)

logger = logging.getLogger(__name__)


def _org_context(organization, user):
    """Build shared context for organization-level templates."""
    memberships = OrganizationMembership.objects.filter(
        organization=organization, is_active=True
    ).select_related("user")
    # Admins see all workspaces (including inactive) so they can reactivate.
    # Normal users see only workspaces they are authorized to access
    # (via workspace_content_queryset), filtered to this organization.
    if can_manage_organization(user, organization):
        workspaces = Workspace.objects.filter(
            organization=organization
        ).order_by("name")
    else:
        workspaces = workspace_content_queryset(user).filter(
            organization=organization
        ).order_by("name")
    return {
        "organization": organization,
        "can_manage_org": can_manage_organization(user, organization),
        "memberships": memberships,
        "workspaces": workspaces,
    }


@login_required
def organization_detail(request, org_slug):
    """Display organization details and its workspaces."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    context = _org_context(organization, request.user)
    context["page_title"] = organization.name
    return render(request, "organizations/organization_detail.html", context)


@login_required
def organization_update(request, org_slug):
    """Edit organization name, slug, or is_active (owner or org admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )

    if request.method == "POST":
        name = request.POST.get("name", "").strip()
        slug = request.POST.get("slug", "").strip()
        is_active = request.POST.get("is_active") == "on"

        try:
            with transaction.atomic():
                update_organization(
                    organization=organization,
                    actor=request.user,
                    name=name,
                    slug=slug,
                    is_active=is_active,
                )
            messages.success(
                request, _("Organization updated successfully.")
            )
            return redirect("organizations:org_detail", org_slug=organization.slug)
        except (ValidationError, PermissionDenied) as exc:
            messages.error(request, str(exc))

    context = _org_context(organization, request.user)
    context["page_title"] = _("Edit Organization")
    context["edit_mode"] = True
    return render(request, "organizations/organization_detail.html", context)


@login_required
def workspace_create(request, org_slug):
    """Create a new workspace in the organization (org owner or admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )

    if request.method == "POST":
        name = request.POST.get("name", "").strip()
        slug = request.POST.get("slug", "").strip()

        try:
            with transaction.atomic():
                workspace = create_workspace(
                    organization=organization,
                    actor=request.user,
                    name=name,
                    slug=slug,
                )
            messages.success(
                request, _("Workspace created successfully.")
            )
            return redirect("organizations:org_detail", org_slug=organization.slug)
        except (ValidationError, PermissionDenied) as exc:
            messages.error(request, str(exc))

    context = _org_context(organization, request.user)
    context["page_title"] = _("Create Workspace")
    context["create_mode"] = True
    return render(request, "organizations/organization_detail.html", context)


@login_required
def workspace_update(request, org_slug, workspace_slug):
    """Edit workspace name, slug, or is_active (org owner or org admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )

    if request.method == "POST":
        name = request.POST.get("name", "").strip()
        slug = request.POST.get("slug", "").strip()
        is_active = request.POST.get("is_active") == "on"

        try:
            with transaction.atomic():
                update_workspace(
                    workspace=workspace,
                    actor=request.user,
                    name=name,
                    slug=slug,
                    is_active=is_active,
                )
            messages.success(
                request, _("Workspace updated successfully.")
            )
            return redirect("organizations:org_detail", org_slug=organization.slug)
        except (ValidationError, PermissionDenied) as exc:
            messages.error(request, str(exc))

    context = _org_context(organization, request.user)
    context["page_title"] = _("Edit Workspace")
    context["workspace"] = workspace
    context["edit_ws_mode"] = True
    return render(request, "organizations/organization_detail.html", context)


@require_POST
@login_required
def workspace_select(request, org_slug, workspace_slug):
    """Select a workspace as the user's active workspace (stored in session).

    POST-only with CSRF protection. Validates access via Service Layer before
    storing active_workspace_id in session.
    """
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="content",
    )

    # Store active workspace in session for cross-request persistence.
    request.session["active_workspace_id"] = workspace.id
    request.session["active_workspace_slug"] = workspace.slug
    request.session["active_org_slug"] = organization.slug

    messages.success(
        request, _("Active workspace set to %(ws)s.") % {"ws": workspace.name}
    )
    return redirect("core:dashboard")


@require_POST
@login_required
def workspace_reactivate(request, org_slug, workspace_slug):
    """Reactivate an inactive workspace (organization owner or admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )

    if workspace.is_active:
        messages.info(request, _("Workspace is already active."))
        return redirect("organizations:org_detail", org_slug=organization.slug)

    try:
        with transaction.atomic():
            update_workspace(
                workspace=workspace,
                actor=request.user,
                name=workspace.name,
                slug=workspace.slug,
                is_active=True,
            )
        messages.success(
            request, _("Workspace %(name)s reactivated.") % {"name": workspace.name}
        )
    except (ValidationError, PermissionDenied) as exc:
        messages.error(request, str(exc))

    return redirect("organizations:org_detail", org_slug=organization.slug)


@login_required
def organization_memberships(request, org_slug):
    """Display and manage organization memberships (owner or org admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    memberships = OrganizationMembership.objects.filter(
        organization=organization
    ).select_related("user").order_by("user__email")
    return render(
        request,
        "organizations/organization_memberships.html",
        {
            "organization": organization,
            "memberships": memberships,
            "page_title": _("Organization Members"),
            "can_manage_org": can_manage_organization(request.user, organization),
        },
    )


@login_required
def workspace_memberships(request, org_slug, workspace_slug):
    """Display and manage workspace memberships."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    # Only users who can manage workspace memberships see this page.
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")
    memberships = WorkspaceMembership.objects.filter(
        workspace=workspace
    ).select_related("user").order_by("user__email")
    return render(
        request,
        "organizations/workspace_memberships.html",
        {
            "organization": organization,
            "workspace": workspace,
            "memberships": memberships,
            "page_title": _("Workspace Members"),
            "can_manage_ws": can_manage_workspace_memberships(request.user, workspace),
            "can_manage_org": can_manage_organization(request.user, organization),
        },
    )


# =====================================================================
# Organization membership management (POST-only)
# =====================================================================

@require_POST
@login_required
def organization_membership_add(request, org_slug):
    """Add a user as an organization member (owner or org admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    email = request.POST.get("email", "").strip().lower()
    role = request.POST.get("role", "member").strip()

    try:
        with transaction.atomic():
            membership = add_organization_member(
                organization=organization,
                actor=request.user,
                user_email=email,
                role=role,
            )
        messages.success(
            request,
            _("Member %(email)s added as %(role)s.")
            % {"email": membership.user.email, "role": membership.role},
        )
    except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect("organizations:org_memberships", org_slug=organization.slug)


@require_POST
@login_required
def organization_membership_role(request, org_slug, user_id):
    """Change an organization member's role (owner or org admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    new_role = request.POST.get("role", "").strip()

    try:
        with transaction.atomic():
            membership = change_organization_membership_role(
                organization=organization,
                actor=request.user,
                user_id=user_id,
                new_role=new_role,
            )
        messages.success(
            request,
            _("Role for %(email)s changed to %(role)s.")
            % {"email": membership.user.email, "role": membership.role},
        )
    except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect("organizations:org_memberships", org_slug=organization.slug)


@require_POST
@login_required
def organization_membership_deactivate(request, org_slug, user_id):
    """Deactivate an organization membership (owner or org admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )

    try:
        with transaction.atomic():
            deactivate_organization_membership(
                organization=organization,
                actor=request.user,
                user_id=user_id,
            )
        messages.success(request, _("Membership deactivated."))
    except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect("organizations:org_memberships", org_slug=organization.slug)


@require_POST
@login_required
def organization_membership_reactivate(request, org_slug, user_id):
    """Reactivate an organization membership (owner or org admin only)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )

    try:
        with transaction.atomic():
            reactivate_organization_membership(
                organization=organization,
                actor=request.user,
                user_id=user_id,
            )
        messages.success(request, _("Membership reactivated."))
    except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect("organizations:org_memberships", org_slug=organization.slug)


# =====================================================================
# Workspace membership management (POST-only)
# =====================================================================

@require_POST
@login_required
def workspace_membership_add(request, org_slug, workspace_slug):
    """Add a user as a workspace member (org owner/admin or ws admin)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    # Only users who can manage workspace memberships can add members.
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")
    email = request.POST.get("email", "").strip().lower()
    role = request.POST.get("role", "member").strip()

    try:
        with transaction.atomic():
            membership = add_workspace_member(
                workspace=workspace,
                actor=request.user,
                user_email=email,
                role=role,
            )
        messages.success(
            request,
            _("Member %(email)s added as %(role)s.")
            % {"email": membership.user.email, "role": membership.role},
        )
    except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect(
        "organizations:workspace_memberships",
        org_slug=organization.slug,
        workspace_slug=workspace.slug,
    )


@require_POST
@login_required
def workspace_membership_role(request, org_slug, workspace_slug, user_id):
    """Change a workspace member's role (org owner/admin or ws admin)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    # Only users who can manage workspace memberships can change roles.
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")
    new_role = request.POST.get("role", "").strip()

    try:
        with transaction.atomic():
            membership = change_workspace_membership_role(
                workspace=workspace,
                actor=request.user,
                user_id=user_id,
                new_role=new_role,
            )
        messages.success(
            request,
            _("Role for %(email)s changed to %(role)s.")
            % {"email": membership.user.email, "role": membership.role},
        )
    except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect(
        "organizations:workspace_memberships",
        org_slug=organization.slug,
        workspace_slug=workspace.slug,
    )


@require_POST
@login_required
def workspace_membership_deactivate(request, org_slug, workspace_slug, user_id):
    """Deactivate a workspace membership."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    # Only users who can manage workspace memberships can deactivate members.
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")

    try:
        with transaction.atomic():
            deactivate_workspace_membership(
                workspace=workspace,
                actor=request.user,
                user_id=user_id,
            )
        messages.success(request, _("Membership deactivated."))
    except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect(
        "organizations:workspace_memberships",
        org_slug=organization.slug,
        workspace_slug=workspace.slug,
    )


@require_POST
@login_required
def workspace_membership_reactivate(request, org_slug, workspace_slug, user_id):
    """Reactivate a workspace membership."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    # Only users who can manage workspace memberships can reactivate members.
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")

    try:
        with transaction.atomic():
            reactivate_workspace_membership(
                workspace=workspace,
                actor=request.user,
                user_id=user_id,
            )
        messages.success(request, _("Membership reactivated."))
    except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect(
        "organizations:workspace_memberships",
        org_slug=organization.slug,
        workspace_slug=workspace.slug,
    )


# =====================================================================
# Invitation management (organization)
# =====================================================================


@login_required
def organization_invitations(request, org_slug):
    """List organization invitations (owner or org admin only).

    Displays status, role, email, invited-by, created date and expiry date.
    Includes an inline send-invitation form for authorized users.
    """
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    invitations = OrganizationInvitation.objects.filter(
        organization=organization
    ).select_related("invited_by").order_by("-created_at")
    return render(
        request,
        "organizations/invitations/organization_invitations.html",
        {
            "organization": organization,
            "invitations": invitations,
            "page_title": _("Organization Invitations"),
            "can_manage_org": can_manage_organization(request.user, organization),
        },
    )


@require_POST
@login_required
def organization_invite_send(request, org_slug):
    """Create and send an organization invitation (POST only, CSRF protected)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    email = request.POST.get("email", "").strip().lower()
    role = request.POST.get("role", "member").strip()

    try:
        with transaction.atomic():
            invitation, _raw_token = create_organization_invitation(
                organization=organization,
                actor=request.user,
                email=email,
                role=role,
                request=request,
            )
        messages.success(
            request,
            _("Invitation sent to %(email)s.") % {"email": invitation.email},
        )
        return redirect("organizations:org_invitations", org_slug=organization.slug)
    except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
        messages.error(request, str(exc))
    except ImproperlyConfigured:
        messages.error(
            request,
            _("Invitation emails are not configured. Contact an administrator."),
        )
    return redirect("organizations:org_invitations", org_slug=organization.slug)


@require_POST
@login_required
def organization_invite_resend(request, org_slug, invitation_id):
    """Resend a pending organization invitation (POST only, CSRF protected)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    try:
        invitation = OrganizationInvitation.objects.get(
            id=invitation_id, organization=organization
        )
    except OrganizationInvitation.DoesNotExist:
        messages.error(request, _("No such organization invitation."))
        return redirect("organizations:org_invitations", org_slug=organization.slug)

    try:
        with transaction.atomic():
            new_invitation, _raw_token = resend_organization_invitation(
                organization=organization,
                actor=request.user,
                email=invitation.email,
                request=request,
            )
        messages.success(
            request,
            _("Invitation resent to %(email)s.") % {"email": new_invitation.email},
        )
    except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
        messages.error(request, str(exc))
    except ImproperlyConfigured:
        messages.error(
            request,
            _("Invitation emails are not configured. Contact an administrator."),
        )
    return redirect("organizations:org_invitations", org_slug=organization.slug)


@require_POST
@login_required
def organization_invite_revoke(request, org_slug, invitation_id):
    """Revoke a pending organization invitation (POST only, CSRF protected)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role="admin"
    )
    try:
        with transaction.atomic():
            revoke_organization_invitation(
                organization=organization,
                actor=request.user,
                invitation_id=invitation_id,
            )
        messages.success(request, _("Invitation revoked."))
    except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect("organizations:org_invitations", org_slug=organization.slug)


# =====================================================================
# Invitation management (workspace)
# =====================================================================


@login_required
def workspace_invitations(request, org_slug, workspace_slug):
    """List workspace invitations (workspace membership-management permission).

    Displays status, role, email, invited-by, created date and expiry date.
    Includes an inline send-invitation form for authorized users.
    """
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied(
            "You do not have permission to manage workspace invitations."
        )
    invitations = WorkspaceInvitation.objects.filter(
        workspace=workspace
    ).select_related("invited_by").order_by("-created_at")
    return render(
        request,
        "organizations/invitations/workspace_invitations.html",
        {
            "organization": organization,
            "workspace": workspace,
            "invitations": invitations,
            "page_title": _("Workspace Invitations"),
            "can_manage_ws": can_manage_workspace_memberships(request.user, workspace),
            "can_manage_org": can_manage_organization(request.user, organization),
        },
    )


@require_POST
@login_required
def workspace_invite_send(request, org_slug, workspace_slug):
    """Create and send a workspace invitation (POST only, CSRF protected)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied(
            "You do not have permission to manage workspace invitations."
        )
    email = request.POST.get("email", "").strip().lower()
    role = request.POST.get("role", "member").strip()

    try:
        with transaction.atomic():
            invitation, _raw_token = create_workspace_invitation(
                workspace=workspace,
                actor=request.user,
                email=email,
                role=role,
                request=request,
            )
        messages.success(
            request,
            _("Invitation sent to %(email)s.") % {"email": invitation.email},
        )
        return redirect(
            "organizations:workspace_invitations",
            org_slug=organization.slug,
            workspace_slug=workspace.slug,
        )
    except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
        messages.error(request, str(exc))
    except ImproperlyConfigured:
        messages.error(
            request,
            _("Invitation emails are not configured. Contact an administrator."),
        )
    return redirect(
        "organizations:workspace_invitations",
        org_slug=organization.slug,
        workspace_slug=workspace.slug,
    )


@require_POST
@login_required
def workspace_invite_resend(request, org_slug, workspace_slug, invitation_id):
    """Resend a pending workspace invitation (POST only, CSRF protected)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied(
            "You do not have permission to manage workspace invitations."
        )
    try:
        invitation = WorkspaceInvitation.objects.get(
            id=invitation_id, workspace=workspace
        )
    except WorkspaceInvitation.DoesNotExist:
        messages.error(request, _("No such workspace invitation."))
        return redirect(
            "organizations:workspace_invitations",
            org_slug=organization.slug,
            workspace_slug=workspace.slug,
        )

    try:
        with transaction.atomic():
            new_invitation, _raw_token = resend_workspace_invitation(
                workspace=workspace,
                actor=request.user,
                email=invitation.email,
                request=request,
            )
        messages.success(
            request,
            _("Invitation resent to %(email)s.") % {"email": new_invitation.email},
        )
    except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
        messages.error(request, str(exc))
    except ImproperlyConfigured:
        messages.error(
            request,
            _("Invitation emails are not configured. Contact an administrator."),
        )
    return redirect(
        "organizations:workspace_invitations",
        org_slug=organization.slug,
        workspace_slug=workspace.slug,
    )


@require_POST
@login_required
def workspace_invite_revoke(request, org_slug, workspace_slug, invitation_id):
    """Revoke a pending workspace invitation (POST only, CSRF protected)."""
    organization = get_authorized_organization(
        user=request.user, org_slug=org_slug, required_role=None
    )
    workspace = get_authorized_workspace(
        user=request.user,
        org_slug=org_slug,
        workspace_slug=workspace_slug,
        required_role=None,
        purpose="management",
    )
    if not can_manage_workspace_memberships(request.user, workspace):
        raise PermissionDenied(
            "You do not have permission to manage workspace invitations."
        )
    try:
        with transaction.atomic():
            revoke_workspace_invitation(
                workspace=workspace,
                actor=request.user,
                invitation_id=invitation_id,
            )
        messages.success(request, _("Invitation revoked."))
    except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
        messages.error(request, str(exc))
    return redirect(
        "organizations:workspace_invitations",
        org_slug=organization.slug,
        workspace_slug=workspace.slug,
    )


# =====================================================================
# Invitation acceptance views
# =====================================================================


# =====================================================================
# Invitation acceptance views
# =====================================================================


@login_required
def accept_organization_invitation_view(request, token):
    """Accept an organization invitation.

    GET: Display a confirmation page showing the invitation details and a
    POST form with CSRF token. Does not consume or modify the invitation.
    POST: Accept the invitation atomically through the service layer.

    Requires authentication. Unauthenticated users are redirected to login.
    Wrong-email users see a safe error page without organization details.
    Expired, revoked, used, or invalid tokens show a safe generic error.
    """
    # Look up the invitation without consuming it.
    # GET is read-only — no select_for_update() here.
    try:
        invitation = OrganizationInvitation.objects.get(
            token_hash=_hash_invitation_token(token)
        )
    except OrganizationInvitation.DoesNotExist:
        invitation = None

    # Validate invitation state.
    invitation_valid = False
    error_message = None
    if invitation is not None:
        if invitation.is_revoked:
            error_message = "This invitation has been revoked."
        elif invitation.used_at is not None:
            error_message = "This invitation has already been used."
        elif invitation.is_expired:
            error_message = "This invitation has expired."
        else:
            invitation_valid = True

    if request.method == "POST":
        # Require authentication for POST.
        if not request.user.is_authenticated:
            messages.error(request, "You must be logged in to accept an invitation.")
            return redirect("accounts:login")

        if not invitation_valid:
            messages.error(request, error_message or "Invalid invitation.")
            return redirect("core:dashboard")

        # Validate email matches.
        if request.user.email.lower() != invitation.email.lower():
            messages.error(
                request, "This invitation is not for your email address."
            )
            return redirect("core:dashboard")

        try:
            membership = accept_organization_invitation(
                user=request.user, token=token
            )
            messages.success(
                request,
                _(
                    "Invitation accepted. You are now a %(role)s of %(org)s."
                    % {"role": membership.role, "org": membership.organization.name}
                ),
            )
        except (ValidationError, PermissionDenied, OrganizationMembershipError) as exc:
            messages.error(request, str(exc))
        return redirect("core:dashboard")

    # GET: Show confirmation page (read-only, no state change).
    if not request.user.is_authenticated:
        # Redirect to login with next pointing back to this confirmation page.
        from django.shortcuts import resolve_url
        login_url = resolve_url("accounts:login")
        return redirect(f"{login_url}?next={request.get_full_path()}")

    if not invitation_valid:
        messages.error(request, error_message or "Invalid invitation.")
        return redirect("core:dashboard")

    # Wrong email: do not reveal organization details.
    if request.user.email.lower() != invitation.email.lower():
        messages.error(
            request, "This invitation is not for your email address."
        )
        return redirect("core:dashboard")

    context = {
        "invitation": invitation,
        "organization": invitation.organization,
        "role": invitation.role,
        "token": token,
    }
    return render(
        request,
        "organizations/invitations/accept_organization.html",
        context,
    )


@login_required
def accept_workspace_invitation_view(request, token):
    """Accept a workspace invitation via GET confirmation page or POST.

    GET: Display a confirmation page showing the invitation details and a
    POST form with CSRF token. Does not consume or modify the invitation.
    POST: Accept the invitation atomically through the service layer.

    Requires authentication. Unauthenticated users are redirected to login.
    Wrong-email users see a safe error page without workspace details.
    Expired, revoked, used, or invalid tokens show a safe generic error.
    """
    # Look up the invitation without consuming it.
    # GET is read-only — no select_for_update() here.
    try:
        invitation = WorkspaceInvitation.objects.get(
            token_hash=_hash_invitation_token(token)
        )
    except WorkspaceInvitation.DoesNotExist:
        invitation = None

    # Validate invitation state.
    invitation_valid = False
    error_message = None
    if invitation is not None:
        if invitation.is_revoked:
            error_message = "This invitation has been revoked."
        elif invitation.used_at is not None:
            error_message = "This invitation has already been used."
        elif invitation.is_expired:
            error_message = "This invitation has expired."
        else:
            invitation_valid = True

    if request.method == "POST":
        # Require authentication for POST.
        if not request.user.is_authenticated:
            messages.error(request, "You must be logged in to accept an invitation.")
            return redirect("accounts:login")

        if not invitation_valid:
            messages.error(request, error_message or "Invalid invitation.")
            return redirect("core:dashboard")

        # Validate email matches.
        if request.user.email.lower() != invitation.email.lower():
            messages.error(
                request, "This invitation is not for your email address."
            )
            return redirect("core:dashboard")

        try:
            membership = accept_workspace_invitation(user=request.user, token=token)
            messages.success(
                request,
                _(
                    "Invitation accepted. You are now a %(role)s of %(ws)s."
                    % {
                        "role": membership.role,
                        "ws": membership.workspace.name,
                    }
                ),
            )
        except (ValidationError, PermissionDenied, WorkspaceMembershipError) as exc:
            messages.error(request, str(exc))
        return redirect("core:dashboard")

    # GET: Show confirmation page.
    if not request.user.is_authenticated:
        from django.shortcuts import resolve_url
        login_url = resolve_url("accounts:login")
        return redirect(f"{login_url}?next={request.get_full_path()}")

    if not invitation_valid:
        messages.error(request, error_message or "Invalid invitation.")
        return redirect("core:dashboard")

    # Wrong email: do not reveal workspace details.
    if request.user.email.lower() != invitation.email.lower():
        messages.error(
            request, "This invitation is not for your email address."
        )
        return redirect("core:dashboard")

    context = {
        "invitation": invitation,
        "workspace": invitation.workspace,
        "organization": invitation.workspace.organization,
        "role": invitation.role,
        "token": token,
    }
    return render(
        request,
        "organizations/invitations/accept_workspace.html",
        context,
    )
