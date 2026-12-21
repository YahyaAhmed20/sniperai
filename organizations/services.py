"""
Membership services and permission enforcement for the organizations app.

All functions use keyword-only arguments and enforce permissions inside the
service layer (not only in views or model.clean()). Multi-step writes are
wrapped in transaction.atomic. Workspace membership's organization-membership
precondition is explicitly enforced in service code; model.clean() alone is
never trusted because save() does not automatically call full_clean().
"""

from django.contrib.auth import get_user_model
from django.core.exceptions import (
    ValidationError, PermissionDenied, ImproperlyConfigured
)
from django.core.mail import send_mail
from django.db import IntegrityError, transaction, models
from django.template.loader import render_to_string
from django.conf import settings
from django.utils import timezone
from django.utils.text import slugify
from django.urls import reverse
from datetime import timedelta

import hashlib
import secrets

from .models import (
    Organization,
    Workspace,
    OrganizationMembership,
    WorkspaceMembership,
    OrganizationInvitation,
    WorkspaceInvitation,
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
        # Inactive workspaces cannot be selected for content access.
        qs = qs.filter(is_active=True)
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

    workspace = qs.first()
    if not workspace:
        raise PermissionDenied("You do not have access to this workspace.")
    return workspace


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


def _unique_slug_for_organization(base_slug):
    """Return a unique organization slug by appending a numeric suffix if needed."""
    slug = base_slug
    counter = 1
    while Organization.objects.filter(slug=slug).exists():
        slug = f"{base_slug}-{counter}"
        counter += 1
    return slug


def _unique_slug_for_workspace(organization, base_slug):
    """Return a unique workspace slug within an organization."""
    slug = base_slug
    counter = 1
    while Workspace.objects.filter(organization=organization, slug=slug).exists():
        slug = f"{base_slug}-{counter}"
        counter += 1
    return slug


def _ensure_workspace_membership(workspace, user):
    """Ensure the owner has an active WorkspaceMembership with role='admin'."""
    try:
        membership = WorkspaceMembership.objects.get(
            workspace=workspace, user=user
        )
        changed = False
        if membership.role != "admin":
            membership.role = "admin"
            changed = True
        if not membership.is_active:
            membership.is_active = True
            changed = True
        if changed:
            membership.save()
    except WorkspaceMembership.DoesNotExist:
        WorkspaceMembership.objects.create(
            workspace=workspace,
            user=user,
            role="admin",
            is_active=True,
        )


def create_organization_with_default_workspace(
    *,
    user,
    name,
    slug=None,
    workspace_name=None,
    workspace_slug=None,
):
    """
    Atomically create an Organization owned by `user`, a default Workspace,
    and a WorkspaceMembership with role='admin' for `user`.

    Idempotent: if the user already owns an active Organization, return the
    existing Organization and its default Workspace without duplicating anything.
    If the Organization exists but has no Workspace, create one.

    Does NOT create an OrganizationMembership for the owner; the owner bypasses
    that check via organization__owner=user in can_access_workspace_content.

    Slug conflicts are resolved by appending a numeric suffix (-1, -2, ...).

    Concurrency protection:
      - UniqueConstraint on Organization.owner (unique_organization_per_owner)
        is the database-level guarantee that a user cannot own more than one
        Organization. Concurrent creation attempts that violate this constraint
        raise IntegrityError, which is caught and converted to returning the
        existing Organization.
      - select_for_update() is used only when an Organization already exists
        (to serialize the idempotent read path). It does NOT protect against
        concurrent creation when no Organization exists yet — only the DB
        constraint does that.
    """
    _require_active_user(user, "create an organization with default workspace")

    if not name or not str(name).strip():
        raise ValidationError("Organization name is required.")

    name = str(name).strip()
    if slug is None:
        slug = slugify(name)
    if not slug:
        slug = "organization"
    if workspace_name is None:
        workspace_name = "Default Workspace"
    if workspace_slug is None:
        workspace_slug = "default"

    MAX_SLUG_RETRIES = 5

    for attempt in range(MAX_SLUG_RETRIES):
        try:
            with transaction.atomic():
                # Lock any existing organizations owned by this user to
                # serialize the idempotent read path. NOTE: this does NOT
                # prevent concurrent creation when no org exists yet — only
                # the UniqueConstraint on owner does that.
                existing_org = (
                    Organization.objects.filter(owner=user)
                    .select_for_update()
                    .first()
                )

                if existing_org is not None:
                    if not existing_org.is_active:
                        raise ValidationError(
                            "You already have an inactive organization. "
                            "Please reactivate it before creating a new one."
                        )
                    # Idempotent path: return existing org and workspace.
                    existing_ws = (
                        Workspace.objects.filter(
                            organization=existing_org, is_active=True
                        )
                        .order_by("created_at")
                        .first()
                    )
                    if existing_ws is None:
                        existing_ws = Workspace.objects.create(
                            organization=existing_org,
                            created_by=user,
                            name=workspace_name,
                            slug=_unique_slug_for_workspace(
                                existing_org, workspace_slug
                            ),
                        )
                    _ensure_workspace_membership(existing_ws, user)
                    return existing_org, existing_ws, False

                # No existing organization — create new one.
                org_slug = _unique_slug_for_organization(slug)
                org = Organization.objects.create(
                    owner=user,
                    name=name,
                    slug=org_slug,
                )
                ws_slug_unique = _unique_slug_for_workspace(
                    org, workspace_slug
                )
                ws = Workspace.objects.create(
                    organization=org,
                    created_by=user,
                    name=workspace_name,
                    slug=ws_slug_unique,
                )
                WorkspaceMembership.objects.create(
                    workspace=ws,
                    user=user,
                    role="admin",
                    is_active=True,
                )
                return org, ws, True

        except IntegrityError:
            # UniqueConstraint on owner violated (concurrent creation) or
            # slug conflict from concurrent request. Regenerate slug and retry.
            if attempt == MAX_SLUG_RETRIES - 1:
                raise ValidationError(
                    "Unable to create organization. Please try again."
                )
            slug = f"{slug}-{attempt + 1}"
            continue

    # Safety net — should not be reached.
    raise ValidationError("Unable to create organization. Please try again.")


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

# =====================================================================
# Invitation helpers
# =====================================================================

def _generate_invitation_token() -> str:
    """Generate a cryptographically secure random invitation token."""
    return secrets.token_urlsafe(32)


def _hash_invitation_token(token: str) -> str:
    """Return the SHA-256 hash of an invitation token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# =====================================================================
# Invitation email helpers
# =====================================================================

def _send_invitation_email(*, user_email, invite_url, template_prefix, context):
    """
    Send an invitation email using the project's email infrastructure.

    Only the raw token (embedded in the invite URL) is sent; it is never
    stored in logs or logged in any form.
    """
    subject_map = {
        "organization_invitation": "Invitation to join organization",
        "workspace_invitation": "Invitation to join workspace",
    }
    subject = subject_map.get(template_prefix, "Invitation")

    text_template = f"organizations/emails/{template_prefix}_email.txt"
    html_template = f"organizations/emails/{template_prefix}_email.html"

    text_message = render_to_string(text_template, context)
    html_message = render_to_string(html_template, context)

    send_mail(
        subject=subject,
        message=text_message,
        from_email=settings.DEFAULT_FROM_EMAIL,
        recipient_list=[user_email],
        html_message=html_message,
        fail_silently=False,
    )


def _require_app_base_url() -> str:
    """
    Ensure APP_BASE_URL is set and valid before generating invitation links.

    Validates settings.APP_BASE_URL via _validate_app_base_url and returns
    the normalized URL. Raises ImproperlyConfigured if APP_BASE_URL is empty
    or invalid. This prevents generating relative invitation URLs that would
    break in production email clients.
    """
    from django.conf import settings
    from urllib.parse import urlparse

    if not settings.APP_BASE_URL:
        raise ImproperlyConfigured(
            "APP_BASE_URL must be set to send invitation emails. "
            "Set APP_BASE_URL environment variable to an absolute URL "
            "(e.g. https://app.example.com)."
        )

    from project.settings import _validate_app_base_url

    return _validate_app_base_url(settings.APP_BASE_URL)


def send_organization_invitation_email(*, invitation, raw_token, request=None):
    """
    Send an organization invitation email with the raw token embedded in
    the invitation URL. The raw token is never stored or logged.

    Uses APP_BASE_URL (configured from environment) rather than the request
    Host header to avoid generating links to attacker-controlled domains.
    """
    app_base_url = _require_app_base_url()
    invite_path = reverse(
        "organizations:accept_organization_invitation", kwargs={"token": raw_token}
    )
    invite_url = f"{app_base_url}{invite_path}"
    _send_invitation_email(
        user_email=invitation.email,
        invite_url=invite_url,
        template_prefix="organization_invitation",
        context={
            "user": type("User", (), {"email": invitation.email})(),
            "organization": invitation.organization,
            "role": invitation.role,
            "invite_url": invite_url,
        },
    )


def send_workspace_invitation_email(*, invitation, raw_token, request=None):
    """
    Send a workspace invitation email with the raw token embedded in
    the invitation URL. The raw token is never stored or logged.
    """
    app_base_url = _require_app_base_url()
    invite_path = reverse(
        "organizations:accept_workspace_invitation", kwargs={"token": raw_token}
    )
    invite_url = f"{app_base_url}{invite_path}"
    _send_invitation_email(
        user_email=invitation.email,
        invite_url=invite_url,
        template_prefix="workspace_invitation",
        context={
            "user": type("User", (), {"email": invitation.email})(),
            "workspace": invitation.workspace,
            "organization": invitation.workspace.organization,
            "role": invitation.role,
            "invite_url": invite_url,
        },
    )


# =====================================================================
# Organization invitation services
# =====================================================================

def create_organization_invitation(
    *,
    organization,
    actor,
    email,
    role="member",
    request=None,
):
    """
    Create an OrganizationInvitation for email to join organization with
    the given `role`.

    Requirements:
      - `actor` must be able to manage organization memberships
        (can_manage_organization).
      - `email` must belong to an existing, active User.
      - No active, unexpired, unrevoked invitation may already exist for the
        same (organization, email).
      - The target user must not already have an active OrganizationMembership
        in this organization (unless they are the owner).
      - Organization owner cannot be invited as a regular member.

    Returns the created OrganizationInvitation and the raw (unhashed) token.
    If `request` is provided, an invitation email is sent to the invitee.
    """
    _require_active_user(actor, "create an organization invitation")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied(
            "You do not have permission to invite members to this organization."
        )
    if role not in ORG_MEMBERSHIP_ROLES:
        raise ValidationError(f"Invalid role: {role}")
    email = email.strip().lower()
    try:
        target_user = User.objects.get(email__iexact=email)
    except User.DoesNotExist:
        raise ValidationError(f"User with email {email} does not exist.")
    _require_active_user(target_user, "invite as an organization member")
    if target_user == organization.owner:
        raise OrganizationMembershipError(
            "The organization owner is implicitly a member and cannot be invited."
        )
    if OrganizationMembership.objects.filter(
        organization=organization, user=target_user, is_active=True
    ).exists():
        raise OrganizationMembershipError(
            f"User {target_user.email} already has an active membership in this organization."
        )
    existing_invitation = OrganizationInvitation.objects.filter(
        organization=organization,
        email=email,
        is_revoked=False,
        used_at__isnull=True,
    ).first()
    if existing_invitation and not existing_invitation.is_expired:
        raise OrganizationMembershipError(
            f"An active invitation already exists for {email} in this organization."
        )
    OrganizationInvitation.objects.filter(
        organization=organization, email=email
    ).exclude(is_revoked=True, used_at__isnull=False).update(is_revoked=True)

    raw_token = _generate_invitation_token()
    token_hash = _hash_invitation_token(raw_token)
    expires_at = timezone.now() + timedelta(hours=24)

    with transaction.atomic():
        invitation = OrganizationInvitation.objects.create(
            organization=organization,
            email=email,
            role=role,
            token_hash=token_hash,
            invited_by=actor,
            expires_at=expires_at,
        )
    if request is not None:
        send_organization_invitation_email(
            invitation=invitation, raw_token=raw_token, request=request
        )
    return invitation, raw_token


def revoke_organization_invitation(*, organization, actor, invitation_id):
    _require_active_user(actor, "revoke an organization invitation")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied(
            "You do not have permission to revoke organization invitations."
        )
    try:
        invitation = OrganizationInvitation.objects.get(
            id=invitation_id, organization=organization
        )
    except OrganizationInvitation.DoesNotExist:
        raise OrganizationMembershipError("No such organization invitation.")
    if invitation.is_revoked:
        raise OrganizationMembershipError("Invitation is already revoked.")
    if invitation.used_at is not None:
        raise OrganizationMembershipError("Invitation has already been used.")
    with transaction.atomic():
        invitation.is_revoked = True
        invitation.save()
    return invitation


def resend_organization_invitation(*, organization, actor, email, request=None):
    _require_active_user(actor, "resend an organization invitation")
    if not can_manage_organization(actor, organization):
        raise PermissionDenied(
            "You do not have permission to resend organization invitations."
        )
    email = email.strip().lower()
    try:
        existing = OrganizationInvitation.objects.get(
            organization=organization, email=email
        )
    except OrganizationInvitation.DoesNotExist:
        raise OrganizationMembershipError(
            f"No invitation exists for {email} in this organization."
        )
    role = existing.role
    existing.is_revoked = True
    existing.save()
    return create_organization_invitation(
        organization=organization, actor=actor, email=email, role=role, request=request
    )


def accept_organization_invitation(*, user, token):
    """
    Accept an OrganizationInvitation atomically.

    Steps:
      1. Look up the invitation by token hash.
      2. Validate: not revoked, not used, not expired.
      3. Validate: invited email matches the authenticated user's email.
      4. Validate: user does not already have an active OrganizationMembership.
      5. Create OrganizationMembership with the invited role.
      6. Mark the invitation as used.

    Returns the created OrganizationMembership.
    """
    if not _user_is_active(user):
        raise ValidationError("User is not active and cannot accept an invitation.")
    token_hash = _hash_invitation_token(token)
    with transaction.atomic():
        try:
            invitation = OrganizationInvitation.objects.select_for_update().get(
                token_hash=token_hash
            )
        except OrganizationInvitation.DoesNotExist:
            raise OrganizationMembershipError("Invalid invitation token.")
        if invitation.is_revoked:
            raise OrganizationMembershipError("Invitation has been revoked.")
        if invitation.used_at is not None:
            raise OrganizationMembershipError("Invitation has already been used.")
        if invitation.is_expired:
            raise OrganizationMembershipError("Invitation has expired.")
        if user.email.lower() != invitation.email.lower():
            raise OrganizationMembershipError(
                "Invitation email does not match your account email."
            )
        # Prevent duplicate membership.
        if OrganizationMembership.objects.filter(
            organization=invitation.organization, user=user, is_active=True
        ).exists():
            raise OrganizationMembershipError(
                f"User {user.email} already has an active membership in this organization."
            )
        if user == invitation.organization.owner:
            raise OrganizationMembershipError(
                "The organization owner is implicitly a member."
            )
        membership = OrganizationMembership.objects.create(
            organization=invitation.organization,
            user=user,
            role=invitation.role,
            is_active=True,
        )
        membership.full_clean()
        invitation.used_at = timezone.now()
        invitation.save(update_fields=["used_at"])
    return membership


# =====================================================================
# Workspace invitation services
# =====================================================================

def create_workspace_invitation(
    *,
    workspace,
    actor,
    email,
    role="member",
    request=None,
):
    _require_active_user(actor, "create a workspace invitation")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to invite members to this workspace."
        )
    if role not in WS_MEMBERSHIP_ROLES:
        raise ValidationError(f"Invalid role: {role}")
    email = email.strip().lower()
    try:
        target_user = User.objects.get(email__iexact=email)
    except User.DoesNotExist:
        raise ValidationError(f"User with email {email} does not exist.")
    _require_active_user(target_user, "invite as a workspace member")
    if target_user != workspace.organization.owner:
        if not OrganizationMembership.objects.filter(
            organization=workspace.organization,
            user=target_user,
            is_active=True,
        ).exists():
            raise WorkspaceMembershipError(
                f"User {target_user.email} must have an active OrganizationMembership "
                "in this organization before being invited to this workspace."
            )
    if target_user == workspace.organization.owner:
        raise WorkspaceMembershipError(
            "The organization owner is implicitly a member of all workspaces."
        )
    if WorkspaceMembership.objects.filter(
        workspace=workspace, user=target_user, is_active=True
    ).exists():
        raise WorkspaceMembershipError(
            f"User {target_user.email} already has an active membership in this workspace."
        )
    existing_invitation = WorkspaceInvitation.objects.filter(
        workspace=workspace,
        email=email,
        is_revoked=False,
        used_at__isnull=True,
    ).first()
    if existing_invitation and not existing_invitation.is_expired:
        raise WorkspaceMembershipError(
            f"An active invitation already exists for {email} in this workspace."
        )
    WorkspaceInvitation.objects.filter(
        workspace=workspace, email=email
    ).exclude(is_revoked=True, used_at__isnull=False).update(is_revoked=True)

    raw_token = _generate_invitation_token()
    token_hash = _hash_invitation_token(raw_token)
    expires_at = timezone.now() + timedelta(hours=24)

    with transaction.atomic():
        invitation = WorkspaceInvitation.objects.create(
            workspace=workspace,
            email=email,
            role=role,
            token_hash=token_hash,
            invited_by=actor,
            expires_at=expires_at,
        )
    if request is not None:
        send_workspace_invitation_email(
            invitation=invitation, raw_token=raw_token, request=request
        )
    return invitation, raw_token


def revoke_workspace_invitation(*, workspace, actor, invitation_id):
    _require_active_user(actor, "revoke a workspace invitation")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to revoke workspace invitations."
        )
    try:
        invitation = WorkspaceInvitation.objects.get(
            id=invitation_id, workspace=workspace
        )
    except WorkspaceInvitation.DoesNotExist:
        raise WorkspaceMembershipError("No such workspace invitation.")
    if invitation.is_revoked:
        raise WorkspaceMembershipError("Invitation is already revoked.")
    if invitation.used_at is not None:
        raise WorkspaceMembershipError("Invitation has already been used.")
    with transaction.atomic():
        invitation.is_revoked = True
        invitation.save()
    return invitation


def resend_workspace_invitation(*, workspace, actor, email, request=None):
    _require_active_user(actor, "resend a workspace invitation")
    if not can_manage_workspace_memberships(actor, workspace):
        raise PermissionDenied(
            "You do not have permission to resend workspace invitations."
        )
    email = email.strip().lower()
    try:
        existing = WorkspaceInvitation.objects.get(
            workspace=workspace, email=email
        )
    except WorkspaceInvitation.DoesNotExist:
        raise WorkspaceMembershipError(
            f"No invitation exists for {email} in this workspace."
        )
    role = existing.role
    existing.is_revoked = True
    existing.save()
    return create_workspace_invitation(
        workspace=workspace, actor=actor, email=email, role=role, request=request
    )


def accept_workspace_invitation(*, user, token):
    if not _user_is_active(user):
        raise ValidationError("User is not active and cannot accept an invitation.")
    token_hash = _hash_invitation_token(token)
    with transaction.atomic():
        try:
            invitation = WorkspaceInvitation.objects.select_for_update().get(
                token_hash=token_hash
            )
        except WorkspaceInvitation.DoesNotExist:
            raise WorkspaceMembershipError("Invalid invitation token.")
        if invitation.is_revoked:
            raise WorkspaceMembershipError("Invitation has been revoked.")
        if invitation.used_at is not None:
            raise WorkspaceMembershipError("Invitation has already been used.")
        if invitation.is_expired:
            raise WorkspaceMembershipError("Invitation has expired.")
        if user.email.lower() != invitation.email.lower():
            raise WorkspaceMembershipError(
                "Invitation email does not match your account email."
            )
        workspace = invitation.workspace
        if user != workspace.organization.owner:
            if not OrganizationMembership.objects.filter(
                organization=workspace.organization,
                user=user,
                is_active=True,
            ).exists():
                raise WorkspaceMembershipError(
                    f"User {user.email} must have an active OrganizationMembership "
                    "in this organization before accepting this workspace invitation."
                )
        if WorkspaceMembership.objects.filter(
            workspace=workspace, user=user, is_active=True
        ).exists():
            raise WorkspaceMembershipError(
                f"User {user.email} already has an active membership in this workspace."
            )
        membership = WorkspaceMembership.objects.create(
            workspace=workspace,
            user=user,
            role=invitation.role,
            is_active=True,
        )
        membership.full_clean()
        invitation.used_at = timezone.now()
        invitation.save(update_fields=["used_at"])
    return membership
