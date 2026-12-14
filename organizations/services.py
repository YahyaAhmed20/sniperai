"""
Membership services and permission enforcement for the organizations app.

All functions use keyword-only arguments and enforce permissions inside the
service layer (not only in views or model.clean()). Multi-step writes are
wrapped in transaction.atomic. Workspace membership's organization-membership
precondition is explicitly enforced in service code; model.clean() alone is
never trusted because save() does not automatically call full_clean().
"""

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError, PermissionDenied
from django.db import IntegrityError, transaction, models

from .models import (
    Organization,
    Workspace,
    OrganizationMembership,
    WorkspaceMembership,
)

User = get_user_model()

# Explicit role ordering — never compare role strings lexicographically.
ROLE_HIERARCHY = {
    "viewer": 1,
    "member": 2,
    "admin": 3,
    "owner": 4,
}

ORG_MEMBERSHIP_ROLES = ["admin", "member", "viewer"]
WS_MEMBERSHIP_ROLES = ["admin", "member", "viewer"]

# Valid values for the required_role parameter in authorized lookups.
VALID_REQUIRED_ROLES = [None, "viewer", "member", "admin", "owner"]


class OrganizationServiceError(Exception):
    """Base exception for organization service failures."""


class WorkspaceServiceError(Exception):
    """Base exception for workspace service failures."""


class OrganizationMembershipError(OrganizationServiceError):
    """Raised for organization membership business-rule violations."""


class WorkspaceMembershipError(WorkspaceServiceError):
    """Raised for workspace membership business-rule violations."""


def role_level(role):
    """Return the numeric level for a role. Unknown roles return 0."""
    return ROLE_HIERARCHY.get(role, 0)


def meets_required_role(user_role, required_role):
    """True if user_role is at or above required_role in the hierarchy."""
    return role_level(user_role) >= role_level(required_role)


def validate_required_role(required_role):
    """Raise ValidationError if required_role is not a recognized value."""
    if required_role not in VALID_REQUIRED_ROLES:
        raise ValidationError(f"Unknown required_role: {required_role!r}")


def _require_active_user(user, operation):
    """Raise ValidationError if the user is not active."""
    if not user.is_active:
        raise ValidationError(f"User is not active and cannot {operation}.")


def _user_is_active(user):
    """Return True if the user exists and is_active is True."""
    return user is not None and user.is_active


# =====================================================================
# Effective role calculation
# =====================================================================

def effective_workspace_role(user, workspace):
    """
    Compute the effective workspace content role for a user.

    The effective role is the most restrictive (lowest level) of:
      - Organization role (owner treated as 'admin')
      - Workspace role

    Returns None if the user has no organization access or no workspace
    access (inactive membership, missing membership, inactive user, etc.).
    An org 'viewer' therefore cannot gain write access merely because their
    workspace role is 'member' or 'admin'.
    """
    if not _user_is_active(user):
        return None

    # Organization role
    if user == workspace.organization.owner:
        org_role = "admin"
    else:
        try:
            om = OrganizationMembership.objects.get(
                organization=workspace.organization,
                user=user,
                is_active=True,
            )
            org_role = om.role
        except OrganizationMembership.DoesNotExist:
            return None

    # Workspace role
    try:
        wm = WorkspaceMembership.objects.get(
            workspace=workspace,
            user=user,
            is_active=True,
        )
        ws_role = wm.role
    except WorkspaceMembership.DoesNotExist:
        return None

    # Effective role = most restrictive (lowest level)
    if role_level(org_role) <= role_level(ws_role):
        return org_role
    return ws_role


# =====================================================================
# Access helpers (read-only, boolean)
# =====================================================================

def can_manage_organization(user, organization):
    """
    True if the user can manage organization settings.

    The organization owner always qualifies (no OrganizationMembership row
    required). Otherwise requires an active OrganizationMembership with
    role='admin'. Inactive users never qualify.
    """
    if not _user_is_active(user):
        return False
    if user == organization.owner:
        return True
    return OrganizationMembership.objects.filter(
        organization=organization,
        user=user,
        is_active=True,
        role="admin",
    ).exists()


def can_manage_workspace_metadata(user, workspace):
    """
    True if the user can manage workspace metadata (name, slug, is_active).

    Qualifies if the user is the organization owner or an active
    organization admin. Workspace admins do NOT qualify for metadata
    management. Inactive users never qualify.
    """
    if not _user_is_active(user):
        return False
    if user == workspace.organization.owner:
        return True
    return OrganizationMembership.objects.filter(
        organization=workspace.organization,
        user=user,
        is_active=True,
        role="admin",
    ).exists()


def can_manage_workspace_memberships(user, workspace):
    """
    True if the user can manage workspace memberships (add/remove/role-change).

    Qualifies if the user is the organization owner, an active organization
    admin, or an active workspace admin whose OrganizationMembership is also
    active. A workspace admin with an inactive OrganizationMembership does
    NOT qualify. Inactive users never qualify.
    """
    if not _user_is_active(user):
        return False
    if user == workspace.organization.owner:
        return True
    # Organization admin can manage memberships.
    if OrganizationMembership.objects.filter(
        organization=workspace.organization,
        user=user,
        is_active=True,
        role="admin",
    ).exists():
        return True
    # Workspace admin requires an active OrganizationMembership in this org.
    if not OrganizationMembership.objects.filter(
        organization=workspace.organization,
        user=user,
        is_active=True,
    ).exists():
        return False
    return WorkspaceMembership.objects.filter(
        workspace=workspace,
        user=user,
        is_active=True,
        role="admin",
    ).exists()


def can_manage_workspace(user, workspace):
    """
    True if the user can manage the workspace (metadata or memberships).

    This is the combined check: metadata OR membership management.
    Kept for backward compatibility; prefer the specific functions above.
    """
    return can_manage_workspace_metadata(user, workspace) or can_manage_workspace_memberships(
        user, workspace
    )


def can_access_workspace_content(user, workspace):
    """
    True if the user can read workspace content.

    Requires:
      1. Organization.is_active == True
      2. Active OrganizationMembership (or user is the organization owner)
      3. Active WorkspaceMembership

    The organization owner bypasses requirement 2 but NOT requirement 3.
    Organization admins do NOT automatically qualify — they still need an
    active WorkspaceMembership. Inactive users never qualify.
    """
    if not _user_is_active(user):
        return False
    if not workspace.organization.is_active:
        return False
    if not workspace.is_active:
        return False
    if user != workspace.organization.owner:
        if not OrganizationMembership.objects.filter(
            organization=workspace.organization,
            user=user,
            is_active=True,
        ).exists():
            return False
    return WorkspaceMembership.objects.filter(
        workspace=workspace,
        user=user,
        is_active=True,
    ).exists()


def can_write_workspace_content(user, workspace):
    """
    True if the user can write workspace content.

    Requires content access plus an effective role of 'member' or higher.
    The effective role is the most restrictive of organization role and
    workspace role, so an org 'viewer' cannot write even if their workspace
    role is 'member' or 'admin'. Inactive users never qualify.
    """
    if not _user_is_active(user):
        return False
    if not can_access_workspace_content(user, workspace):
        return False
    effective = effective_workspace_role(user, workspace)
    if effective is None:
        return False
    return meets_required_role(effective, "member")


# =====================================================================
# Authorized lookups (queryset-scoped, never trust raw IDs)
# =====================================================================

def organization_management_queryset(user):
    """
    Organizations the user can manage: owned by the user, or where the user
    is an active organization admin.
    """
    return Organization.objects.filter(
        models.Q(owner=user)
        | models.Q(
            memberships__user=user,
            memberships__is_active=True,
            memberships__role="admin",
        )
    ).distinct()


def organization_access_queryset(user):
    """
    Organizations the user can access at all: owned by the user, or where
    the user has any active organization membership.
    """
    return Organization.objects.filter(
        models.Q(owner=user) | models.Q(memberships__user=user, memberships__is_active=True)
    ).distinct()


def workspace_management_queryset(user):
    """
    Workspaces in organizations the user can manage (metadata or memberships).

    Owner and org admin can see all workspaces in their organizations.
    Workspace admin can see only workspaces where they have an active
    WorkspaceMembership and an active OrganizationMembership.
    """
    if not _user_is_active(user):
        return Workspace.objects.none()
    # Owner and org admin: all workspaces in manageable organizations.
    manageable_orgs = organization_management_queryset(user)
    if manageable_orgs.filter(owner=user).exists() or manageable_orgs.filter(
        memberships__user=user, memberships__is_active=True, memberships__role="admin"
    ).exists():
        return Workspace.objects.filter(organization__in=manageable_orgs)
    # Workspace admin: only workspaces where they have active memberships.
    return Workspace.objects.filter(
        organization__in=manageable_orgs,
        memberships__user=user,
        memberships__is_active=True,
        memberships__role="admin",
    ).distinct()


def workspace_content_queryset(user):
    """
    Workspaces where the user satisfies the content-access policy.

    Uses a single queryset with explicit Q conditions rather than trusting
    raw IDs. distinct() avoids duplicate rows from joins. Inactive users get
    an empty queryset.
    """
    if not _user_is_active(user):
        return Workspace.objects.none()
    return Workspace.objects.filter(
        is_active=True,
        organization__is_active=True,
        memberships__user=user,
        memberships__is_active=True,
    ).filter(
        models.Q(organization__owner=user)
        | models.Q(
            organization__memberships__user=user,
            organization__memberships__is_active=True,
        )
    ).distinct()


def get_authorized_organization(*, user, org_slug, required_role=None):
    """
    Return an Organization the user is authorized to reference.

    required_role='admin' restricts to the management queryset.
    required_role=None uses the access queryset.
    Raises ValidationError for unknown required_role values.
    Raises PermissionDenied (not DoesNotExist) to avoid leaking existence
    of cross-tenant objects. Inactive users always get PermissionDenied.
    """
    validate_required_role(required_role)
    if not _user_is_active(user):
        raise PermissionDenied("You do not have access to this organization.")
    if required_role == "admin":
        qs = organization_management_queryset(user)
    else:
        qs = organization_access_queryset(user)
    try:
        return qs.get(slug=org_slug)
    except Organization.DoesNotExist:
        raise PermissionDenied("You do not have access to this organization.")


def get_authorized_workspace(
    *, user, org_slug, workspace_slug, required_role=None, purpose="content"
):
    """
    Return a Workspace the user is authorized to reference.

    purpose:
      - "content": full content-access policy (org active + org membership +
        workspace membership). Owner still needs WorkspaceMembership.
      - "management": resolve for metadata or membership management.
        Owner or org admin can resolve without WorkspaceMembership.
        Workspace admin can resolve with active OrgMembership.

    required_role applies to the WorkspaceMembership role level (content
    purpose only). Raises ValidationError for unknown required_role values.
    Raises PermissionDenied to avoid leaking cross-tenant existence.
    Inactive users always get PermissionDenied.
    """
    validate_required_role(required_role)
    if purpose not in ("content", "management"):
        raise ValidationError(f"Invalid purpose: {purpose!r}")
    if not _user_is_active(user):
        raise PermissionDenied("You do not have access to this workspace.")

    base_qs = Workspace.objects.filter(
        organization__slug=org_slug,
        slug=workspace_slug,
    )

    if purpose == "content":
        qs = base_qs.filter(
            organization__is_active=True,
            memberships__user=user,
            memberships__is_active=True,
        ).filter(
            models.Q(organization__owner=user)
            | models.Q(
                organization__memberships__user=user,
                organization__memberships__is_active=True,
            )
        )
        if required_role:
            qs = qs.filter(
                memberships__role__in=_roles_at_or_above(required_role)
            )
    else:  # management
        # Owner or org admin: no WorkspaceMembership required.
        qs = base_qs.filter(
            models.Q(organization__owner=user)
            | models.Q(
                organization__memberships__user=user,
                organization__memberships__is_active=True,
                organization__memberships__role="admin",
            )
        )
        # Workspace admin: requires active OrganizationMembership.
        qs = qs | base_qs.filter(
            organization__is_active=True,
            organization__memberships__user=user,
            organization__memberships__is_active=True,
            memberships__user=user,
            memberships__is_active=True,
            memberships__role="admin",
        )
        qs = qs.distinct()

    try:
        return qs.get()
    except Workspace.DoesNotExist:
        raise PermissionDenied("You do not have access to this workspace.")


def _roles_at_or_above(role):
    """Return membership role strings at or above the given role level."""
    level = role_level(role)
    return [r for r, lvl in ROLE_HIERARCHY.items() if lvl >= level and r != "owner"]


# =====================================================================
# Organization services
# =====================================================================

def create_organization(*, owner, name, slug):
    """Create a new Organization owned by `owner`. No membership row is created."""
    _require_active_user(owner, "create an organization")
    try:
        with transaction.atomic():
            org = Organization.objects.create(owner=owner, name=name, slug=slug)
    except IntegrityError as exc:
        raise ValidationError(f"Organization could not be created: {exc}")
    return org


def update_organization(*, organization, actor, **fields):
    """
    Update allowed fields (name, slug, is_active) on an organization.

    Requires can_manage_organization(actor, organization).
    """
    _require_active_user(actor, "update an organization")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied("You do not have permission to manage this organization.")
    allowed = {"name", "slug", "is_active"}
    for key, value in fields.items():
        if key not in allowed:
            raise ValidationError(f"Field '{key}' is not updatable.")
        setattr(organization, key, value)
    try:
        with transaction.atomic():
            organization.full_clean()
            organization.save()
    except IntegrityError as exc:
        raise ValidationError(f"Organization could not be updated: {exc}")
    return organization


def delete_organization(*, organization, actor):
    """Delete an organization. Only the owner may do this."""
    _require_active_user(actor, "delete an organization")
    if actor != organization.owner:
        raise PermissionDenied("Only the organization owner can delete the organization.")
    with transaction.atomic():
        organization.delete()


def add_organization_member(*, organization, actor, user_email, role):
    """
    Add a user as an organization member.

    Behavior:
      - No existing row -> create active membership.
      - Inactive row exists -> raise OrganizationMembershipError (use reactivation).
      - Active row exists -> raise OrganizationMembershipError (duplicate).
    """
    _require_active_user(actor, "add an organization member")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied("You do not have permission to manage organization memberships.")
    if role not in ORG_MEMBERSHIP_ROLES:
        raise ValidationError(f"Invalid role: {role}")
    try:
        target_user = User.objects.get(email__iexact=user_email)
    except User.DoesNotExist:
        raise ValidationError(f"User with email '{user_email}' does not exist.")
    _require_active_user(target_user, "add as an organization member")
    if target_user == organization.owner:
        raise OrganizationMembershipError(
            "The organization owner is implicitly a member and cannot be added as a regular member."
        )
    try:
        with transaction.atomic():
            existing = (
                OrganizationMembership.objects.filter(
                    organization=organization, user=target_user
                )
                .select_for_update()
                .first()
            )
            if existing:
                if existing.is_active:
                    raise OrganizationMembershipError(
                        f"User '{target_user.email}' already has an active membership in this organization."
                    )
                raise OrganizationMembershipError(
                    f"User '{target_user.email}' has an inactive membership. "
                    "Use reactivate_organization_membership instead."
                )
            membership = OrganizationMembership(
                organization=organization,
                user=target_user,
                role=role,
                is_active=True,
            )
            membership.full_clean()
            membership.save()
    except IntegrityError as exc:
        raise OrganizationMembershipError(
            f"Could not create organization membership: {exc}"
        )
    return membership


def remove_organization_member(*, organization, actor, user_id):
    """Remove a user's organization membership. The owner cannot be removed."""
    _require_active_user(actor, "remove an organization member")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied("You do not have permission to manage organization memberships.")
    try:
        membership = OrganizationMembership.objects.get(
            organization=organization, user_id=user_id
        )
    except OrganizationMembership.DoesNotExist:
        raise OrganizationMembershipError("No such organization membership.")
    if membership.user == organization.owner:
        raise OrganizationMembershipError("Cannot remove the organization owner.")
    with transaction.atomic():
        membership.delete()


def deactivate_organization_membership(*, organization, actor, user_id):
    """Set is_active=False on an organization membership. The owner cannot be deactivated."""
    _require_active_user(actor, "deactivate an organization membership")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied("You do not have permission to manage organization memberships.")
    try:
        membership = OrganizationMembership.objects.get(
            organization=organization, user_id=user_id
        )
    except OrganizationMembership.DoesNotExist:
        raise OrganizationMembershipError("No such organization membership.")
    if membership.user == organization.owner:
        raise OrganizationMembershipError("Cannot deactivate the organization owner.")
    if not membership.is_active:
        raise OrganizationMembershipError("Membership is already inactive.")
    with transaction.atomic():
        membership.is_active = False
        membership.save()


def reactivate_organization_membership(*, organization, actor, user_id):
    """
    Set is_active=True on an organization membership.

    Revalidates that the target user is active. The owner cannot be reactivated
    (owner does not require a membership row).
    """
    _require_active_user(actor, "reactivate an organization membership")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied("You do not have permission to manage organization memberships.")
    try:
        membership = OrganizationMembership.objects.get(
            organization=organization, user_id=user_id
        )
    except OrganizationMembership.DoesNotExist:
        raise OrganizationMembershipError("No such organization membership.")
    if membership.user == organization.owner:
        raise OrganizationMembershipError("The organization owner does not require membership reactivation.")
    if membership.is_active:
        raise OrganizationMembershipError("Membership is already active.")
    target_user = membership.user
    _require_active_user(target_user, "reactivate membership for")
    with transaction.atomic():
        membership.is_active = True
        membership.save()
    return membership


def change_organization_membership_role(*, organization, actor, user_id, new_role):
    """Change an organization membership's role. The owner's role cannot be changed."""
    _require_active_user(actor, "change an organization membership role")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied("You do not have permission to change organization membership roles.")
    if new_role not in ORG_MEMBERSHIP_ROLES:
        raise ValidationError(f"Invalid role: {new_role}")
    try:
        membership = OrganizationMembership.objects.get(
            organization=organization, user_id=user_id
        )
    except OrganizationMembership.DoesNotExist:
        raise OrganizationMembershipError("No such organization membership.")
    if membership.user == organization.owner:
        raise OrganizationMembershipError("Cannot change the organization owner's role.")
    with transaction.atomic():
        membership.role = new_role
        membership.full_clean()
        membership.save()
    return membership


# =====================================================================
# Workspace services
# =====================================================================

def create_workspace(*, organization, actor, name, slug):
    """Create a new Workspace in an organization. Requires org management permission."""
    _require_active_user(actor, "create a workspace")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied("You do not have permission to create workspaces in this organization.")
    if not organization.is_active:
        raise ValidationError("Cannot create a workspace in an inactive organization.")
    try:
        with transaction.atomic():
            workspace = Workspace.objects.create(
                organization=organization,
                created_by=actor,
                name=name,
                slug=slug,
            )
    except IntegrityError as exc:
        raise ValidationError(f"Workspace could not be created: {exc}")
    return workspace


def update_workspace(*, workspace, actor, **fields):
    """
    Update allowed fields (name, slug, is_active) on a workspace.

    Requires can_manage_workspace_metadata(actor, workspace) — owner or
    organization admin. Workspace admins cannot modify workspace metadata.
    """
    _require_active_user(actor, "update a workspace")
    if not can_manage_workspace_metadata(actor, workspace):
        raise PermissionDenied("You do not have permission to manage this workspace metadata.")
    allowed = {"name", "slug", "is_active"}
    for key, value in fields.items():
        if key not in allowed:
            raise ValidationError(f"Field '{key}' is not updatable.")
        setattr(workspace, key, value)
    try:
        with transaction.atomic():
            workspace.full_clean()
            workspace.save()
    except IntegrityError as exc:
        raise ValidationError(f"Workspace could not be updated: {exc}")
    return workspace


def delete_workspace(*, workspace, actor):
    """Delete a workspace. Requires organization owner or organization admin."""
    _require_active_user(actor, "delete a workspace")
    if actor != workspace.organization.owner:
        if not OrganizationMembership.objects.filter(
            organization=workspace.organization,
            user=actor,
            is_active=True,
            role="admin",
        ).exists():
            raise PermissionDenied("You do not have permission to delete this workspace.")
    with transaction.atomic():
        workspace.delete()


def add_workspace_member(*, workspace, actor, user_email, role):
    """
    Add a user as a workspace member.

    Preconditions enforced in service code (not relying on model.clean()):
      - Actor can manage workspace memberships.
      - Target user is active.
      - Target user has an active OrganizationMembership in the workspace's
        organization (or is the organization owner).
      - No active WorkspaceMembership already exists for (workspace, user).
      - If an inactive row exists, raise instructing caller to reactivate.
    """
    _require_active_user(actor, "add a workspace member")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")
    if role not in WS_MEMBERSHIP_ROLES:
        raise ValidationError(f"Invalid role: {role}")
    try:
        target_user = User.objects.get(email__iexact=user_email)
    except User.DoesNotExist:
        raise ValidationError(f"User with email '{user_email}' does not exist.")
    _require_active_user(target_user, "add as a workspace member")
    if target_user != workspace.organization.owner:
        if not OrganizationMembership.objects.filter(
            organization=workspace.organization,
            user=target_user,
            is_active=True,
        ).exists():
            raise WorkspaceMembershipError(
                f"User '{target_user.email}' must have an active OrganizationMembership "
                "in this organization before joining a workspace."
            )
    try:
        with transaction.atomic():
            existing = (
                WorkspaceMembership.objects.filter(workspace=workspace, user=target_user)
                .select_for_update()
                .first()
            )
            if existing:
                if existing.is_active:
                    raise WorkspaceMembershipError(
                        f"User '{target_user.email}' already has an active membership in this workspace."
                    )
                raise WorkspaceMembershipError(
                    f"User '{target_user.email}' has an inactive workspace membership. "
                    "Use reactivate_workspace_membership instead."
                )
            membership = WorkspaceMembership(
                workspace=workspace,
                user=target_user,
                role=role,
                is_active=True,
            )
            membership.full_clean()
            membership.save()
    except IntegrityError as exc:
        raise WorkspaceMembershipError(f"Could not create workspace membership: {exc}")
    return membership


def remove_workspace_member(*, workspace, actor, user_id):
    """
    Remove a user's workspace membership.

    Prevents removal of the last active Workspace Admin. The count/check and
    mutation are performed inside transaction.atomic with a select_for_update
    lock on the Workspace row to prevent concurrent last-admin removal.
    """
    _require_active_user(actor, "remove a workspace member")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")
    with transaction.atomic():
        # Lock the workspace row to serialize last-admin checks.
        Workspace.objects.select_for_update().get(pk=workspace.pk)
        try:
            membership = WorkspaceMembership.objects.select_for_update().get(
                workspace=workspace, user_id=user_id
            )
        except WorkspaceMembership.DoesNotExist:
            raise WorkspaceMembershipError("No such workspace membership.")
        if membership.role == "admin":
            active_admins = WorkspaceMembership.objects.filter(
                workspace=workspace, is_active=True, role="admin"
            ).count()
            if active_admins <= 1:
                raise WorkspaceMembershipError(
                    "Cannot remove the last active Workspace Admin."
                )
        membership.delete()


def deactivate_workspace_membership(*, workspace, actor, user_id):
    """Set is_active=False on a workspace membership. Protects last active admin."""
    _require_active_user(actor, "deactivate a workspace membership")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")
    with transaction.atomic():
        Workspace.objects.select_for_update().get(pk=workspace.pk)
        try:
            membership = WorkspaceMembership.objects.select_for_update().get(
                workspace=workspace, user_id=user_id
            )
        except WorkspaceMembership.DoesNotExist:
            raise WorkspaceMembershipError("No such workspace membership.")
        if not membership.is_active:
            raise WorkspaceMembershipError("Membership is already inactive.")
        if membership.role == "admin":
            active_admins = WorkspaceMembership.objects.filter(
                workspace=workspace, is_active=True, role="admin"
            ).count()
            if active_admins <= 1:
                raise WorkspaceMembershipError(
                    "Cannot deactivate the last active Workspace Admin."
                )
        membership.is_active = False
        membership.save()


def reactivate_workspace_membership(*, workspace, actor, user_id):
    """
    Set is_active=True on a workspace membership.

    Revalidates that the target user is active and has an active
    OrganizationMembership in the workspace's organization (unless owner).
    The organization owner can be granted WorkspaceMembership without an
    OrganizationMembership row.
    """
    _require_active_user(actor, "reactivate a workspace membership")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied("You do not have permission to manage workspace memberships.")
    try:
        membership = WorkspaceMembership.objects.select_for_update().get(
            workspace=workspace, user_id=user_id
        )
    except WorkspaceMembership.DoesNotExist:
        raise WorkspaceMembershipError("No such workspace membership.")
    if membership.is_active:
        raise WorkspaceMembershipError("Membership is already active.")
    target_user = membership.user
    _require_active_user(target_user, "reactivate membership for")
    if target_user != workspace.organization.owner:
        if not OrganizationMembership.objects.filter(
            organization=workspace.organization,
            user=target_user,
            is_active=True,
        ).exists():
            raise WorkspaceMembershipError(
                f"User '{target_user.email}' does not have an active OrganizationMembership "
                "in this organization."
            )
    with transaction.atomic():
        membership.is_active = True
        membership.save()
        membership.full_clean()
    return membership


def change_workspace_membership_role(*, workspace, actor, user_id, new_role):
    """
    Change a workspace membership's role.

    Protects against:
      - Self-promotion to admin.
      - Demoting/deactivating the last active Workspace Admin.
    The count/check and mutation are performed inside transaction.atomic
    with a select_for_update lock on the Workspace row.
    """
    _require_active_user(actor, "change a workspace membership role")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied("You do not have permission to change workspace membership roles.")
    if new_role not in WS_MEMBERSHIP_ROLES:
        raise ValidationError(f"Invalid role: {new_role}")
    with transaction.atomic():
        Workspace.objects.select_for_update().get(pk=workspace.pk)
        try:
            membership = WorkspaceMembership.objects.select_for_update().get(
                workspace=workspace, user_id=user_id
            )
        except WorkspaceMembership.DoesNotExist:
            raise WorkspaceMembershipError("No such workspace membership.")
        # Prevent self-promotion to admin.
        if membership.user == actor and new_role == "admin" and membership.role != "admin":
            raise PermissionDenied("You cannot promote yourself to Workspace Admin.")
        # Protect last active admin from demotion.
        if membership.role == "admin" and new_role != "admin":
            active_admins = WorkspaceMembership.objects.filter(
                workspace=workspace, is_active=True, role="admin"
            ).count()
            if active_admins <= 1:
                raise WorkspaceMembershipError(
                    "Cannot demote the last active Workspace Admin."
                )
        membership.role = new_role
        membership.full_clean()
        membership.save()
    return membership
