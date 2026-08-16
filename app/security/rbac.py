"""Central commercial identity, permission, and tenant-scope enforcement."""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Any
from urllib.parse import unquote, urlsplit

from flask import abort, g, redirect, request, session, url_for

from app.extensions import db
from app.models import AdminUser, CommercialAuditLog, Organization, OrganizationUser


PLATFORM_ADMIN = "platform_admin"
ORGANIZATION_ADMIN = "organization_admin"
SECURITY_MANAGER = "security_manager"
SECURITY_ANALYST = "security_analyst"
AUDITOR = "auditor"
API_OPERATOR = "api_operator"
READ_ONLY = "read_only"

ORGANIZATION_ROLES = (
    ORGANIZATION_ADMIN,
    SECURITY_MANAGER,
    SECURITY_ANALYST,
    AUDITOR,
    API_OPERATOR,
    READ_ONLY,
)

PERMISSIONS = frozenset(
    {
        "organizations.view_all",
        "organizations.manage",
        "users.view",
        "users.create",
        "users.update",
        "users.disable",
        "users.assign_roles",
        "detections.create",
        "detections.view",
        "detections.review",
        "investigations.view",
        "investigations.manage",
        "audit.view",
        "api_credentials.view",
        "api_credentials.create",
        "api_credentials.revoke",
        "models.view",
        "models.manage",
        "system_health.view",
        "settings.view",
        "settings.manage",
        "reports.export",
    }
)

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    PLATFORM_ADMIN: PERMISSIONS,
    ORGANIZATION_ADMIN: frozenset(
        {
            "users.view",
            "users.create",
            "users.update",
            "users.disable",
            "users.assign_roles",
            "detections.create",
            "detections.view",
            "detections.review",
            "investigations.view",
            "investigations.manage",
            "audit.view",
            "api_credentials.view",
            "api_credentials.create",
            "api_credentials.revoke",
            "models.view",
            "settings.view",
            "settings.manage",
            "reports.export",
        }
    ),
    SECURITY_MANAGER: frozenset(
        {
            "users.view",
            "detections.create",
            "detections.view",
            "detections.review",
            "investigations.view",
            "investigations.manage",
            "audit.view",
            "models.view",
            "reports.export",
        }
    ),
    SECURITY_ANALYST: frozenset(
        {
            "detections.create",
            "detections.view",
            "detections.review",
            "investigations.view",
            "investigations.manage",
            "models.view",
        }
    ),
    AUDITOR: frozenset(
        {
            "detections.view",
            "investigations.view",
            "audit.view",
            "models.view",
            "reports.export",
        }
    ),
    API_OPERATOR: frozenset(
        {
            "detections.create",
            "detections.view",
            "api_credentials.view",
            "api_credentials.create",
            "api_credentials.revoke",
        }
    ),
    READ_ONLY: frozenset(
        {
            "detections.view",
            "investigations.view",
            "audit.view",
            "models.view",
            "settings.view",
        }
    ),
}

ROLE_ALIASES = {
    "admin": PLATFORM_ADMIN,
    "analyst": SECURITY_ANALYST,
}

COMMERCIAL_SESSION_KEYS = (
    "commercial_user_id",
    "commercial_auth_version",
    "commercial_organization_id",
    "commercial_email",
)
ADMIN_SESSION_KEYS = ("admin_user_id", "admin_username", "admin_auth_version")
PLATFORM_CONTEXT_KEY = "platform_organization_id"


def canonical_role(role: str | None) -> str:
    normalized = (role or "").strip().casefold()
    return ROLE_ALIASES.get(normalized, normalized)


def is_platform_admin_role(role: str | None) -> bool:
    return canonical_role(role) == PLATFORM_ADMIN


@dataclass(frozen=True)
class CommercialPrincipal:
    principal_type: str
    id: int
    display_name: str
    email: str
    role: str
    organization_id: int | None
    organization_name: str | None
    permissions: frozenset[str]
    selected_organization_id: int | None = None
    selected_organization_name: str | None = None
    setup_required: bool = False

    @property
    def is_platform_admin(self) -> bool:
        return self.role == PLATFORM_ADMIN

    @property
    def tenant_id(self) -> int | None:
        if self.is_platform_admin:
            return self.selected_organization_id
        return self.organization_id

    @property
    def tenant_name(self) -> str | None:
        if self.is_platform_admin:
            return self.selected_organization_name
        return self.organization_name

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    def to_template_dict(self) -> dict[str, Any]:
        return {
            "principal_type": self.principal_type,
            "id": self.id,
            "display_name": self.display_name,
            "email": self.email,
            "role": self.role,
            "organization_id": self.organization_id,
            "organization_name": self.organization_name,
            "permissions": sorted(self.permissions),
            "is_platform_admin": self.is_platform_admin,
            "selected_organization_id": self.selected_organization_id,
            "selected_organization_name": self.selected_organization_name,
            "tenant_id": self.tenant_id,
            "tenant_name": self.tenant_name,
            "setup_required": self.setup_required,
        }


def _clear_keys(keys: tuple[str, ...]) -> None:
    for key in keys:
        session.pop(key, None)


def clear_commercial_identity() -> None:
    _clear_keys(COMMERCIAL_SESSION_KEYS)


def clear_admin_identity() -> None:
    _clear_keys(ADMIN_SESSION_KEYS)
    session.pop(PLATFORM_CONTEXT_KEY, None)


def _organization_principal() -> CommercialPrincipal | None:
    user_id = session.get("commercial_user_id")
    if user_id is None:
        return None
    user = db.session.get(OrganizationUser, user_id)
    organization = user.organization if user is not None else None
    session_version = session.get("commercial_auth_version")
    role = canonical_role(user.role) if user is not None else ""
    setup_status = (user.setup_status or "").strip().casefold() if user is not None else ""
    if (
        user is None
        or organization is None
        or not user.is_active
        or not organization.is_active
        or role not in ORGANIZATION_ROLES
        or setup_status not in {"active", "complete", "completed", "setup_required"}
        or session_version != user.auth_version
    ):
        clear_commercial_identity()
        return None
    return CommercialPrincipal(
        principal_type="organization_user",
        id=user.id,
        display_name=user.full_name.strip() or user.email,
        email=user.email,
        role=role,
        organization_id=organization.id,
        organization_name=organization.name,
        permissions=ROLE_PERMISSIONS[role],
        setup_required=setup_status == "setup_required",
    )


def _platform_principal() -> CommercialPrincipal | None:
    admin_id = session.get("admin_user_id")
    if admin_id is None:
        return None
    user = db.session.get(AdminUser, admin_id)
    session_version = session.get("admin_auth_version")
    if (
        user is None
        or not user.is_active
        or not is_platform_admin_role(user.role)
        or session_version != user.auth_version
    ):
        clear_admin_identity()
        return None
    selected_id = session.get(PLATFORM_CONTEXT_KEY)
    selected = db.session.get(Organization, selected_id) if selected_id is not None else None
    if selected_id is not None and (selected is None or not selected.is_active):
        session.pop(PLATFORM_CONTEXT_KEY, None)
        selected = None
    return CommercialPrincipal(
        principal_type="platform_admin",
        id=user.id,
        display_name=user.username,
        email=user.email,
        role=PLATFORM_ADMIN,
        organization_id=None,
        organization_name=None,
        permissions=ROLE_PERMISSIONS[PLATFORM_ADMIN],
        selected_organization_id=selected.id if selected is not None else None,
        selected_organization_name=selected.name if selected is not None else None,
    )


def current_principal() -> CommercialPrincipal | None:
    if hasattr(g, "commercial_principal"):
        return g.commercial_principal
    principal = _organization_principal() or _platform_principal()
    g.commercial_principal = principal
    return principal


def safe_next_url(target: str | None) -> str | None:
    if not target:
        return None
    decoded = unquote(target)
    destination = urlsplit(decoded)
    if (
        "\\" in decoded
        or any(ord(character) < 32 for character in decoded)
        or not decoded.startswith("/")
        or decoded.startswith("//")
        or destination.scheme
        or destination.netloc
    ):
        return None
    return target


def _commit_denial_audit(
    *,
    organization_id: int | None = None,
    resource_type: str,
    resource_id: str | None,
    principal: CommercialPrincipal | None,
) -> None:
    """Persist only denial evidence, never unrelated pending application writes."""
    db.session.rollback()
    record_commercial_event(
        "UNAUTHORIZED_ACCESS_ATTEMPT",
        organization_id=organization_id,
        resource_type=resource_type,
        resource_id=resource_id,
        principal=principal,
    )
    db.session.commit()


def _authenticated_or_redirect():
    principal = current_principal()
    if principal is None:
        return None, redirect(url_for("commercial.login", next=request.path))
    if principal.setup_required and request.endpoint not in {
        "commercial.change_password",
        "commercial.logout",
    }:
        return None, redirect(url_for("commercial.change_password"))
    return principal, None


def commercial_login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        _, response = _authenticated_or_redirect()
        return response or view(*args, **kwargs)

    return wrapped


def permission_required(permission: str):
    if permission not in PERMISSIONS:
        raise ValueError(f"Unknown permission: {permission}")

    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            principal, response = _authenticated_or_redirect()
            if response is not None:
                return response
            if principal is None or not principal.can(permission):
                _commit_denial_audit(
                    resource_type="route",
                    resource_id=request.endpoint,
                    principal=principal,
                )
                abort(403)
            return view(*args, **kwargs)

        return wrapped

    return decorator


def platform_admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        principal, response = _authenticated_or_redirect()
        if response is not None:
            return response
        if principal is None or not principal.is_platform_admin:
            _commit_denial_audit(
                resource_type="route",
                resource_id=request.endpoint,
                principal=principal,
            )
            abort(403)
        return view(*args, **kwargs)

    return wrapped


def tenant_scope(query, organization_column, principal: CommercialPrincipal | None = None):
    identity = principal or current_principal()
    if identity is None:
        abort(401)
    if identity.tenant_id is not None:
        query = query.filter(organization_column == identity.tenant_id)
    return query


def require_tenant_access(organization_id: int, principal: CommercialPrincipal | None = None) -> None:
    identity = principal or current_principal()
    if identity is None:
        abort(401)
    if not identity.is_platform_admin and identity.organization_id != organization_id:
        _commit_denial_audit(
            organization_id=identity.organization_id,
            resource_type="organization",
            resource_id=str(organization_id),
            principal=identity,
        )
        abort(404)
    if identity.is_platform_admin and identity.tenant_id is not None and identity.tenant_id != organization_id:
        _commit_denial_audit(
            organization_id=identity.tenant_id,
            resource_type="organization",
            resource_id=str(organization_id),
            principal=identity,
        )
        abort(404)


def record_commercial_event(
    event_type: str,
    *,
    organization_id: int | None = None,
    actor_type: str | None = None,
    actor_id: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
    principal: CommercialPrincipal | None = None,
) -> CommercialAuditLog:
    identity = principal
    if identity is None and (actor_type is None or actor_id is None):
        identity = current_principal()
    if identity is not None:
        actor_type = actor_type or identity.principal_type
        actor_id = actor_id or str(identity.id)
        organization_id = organization_id if organization_id is not None else identity.tenant_id
    event = CommercialAuditLog(
        organization_id=organization_id,
        actor_type=actor_type or "anonymous",
        actor_id=actor_id,
        event_type=event_type,
        resource_type=resource_type,
        resource_id=resource_id,
        ip_address=request.remote_addr,
    )
    db.session.add(event)
    return event
