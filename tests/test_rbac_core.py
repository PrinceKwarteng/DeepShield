import pytest
from flask import Flask, g, session
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from werkzeug.exceptions import NotFound, Unauthorized

from app.extensions import db
from app.models import (
    AdminUser,
    CommercialAuditLog,
    CommercialDetection,
    Organization,
    OrganizationUser,
)
from app.security.csrf import csrf_protected, csrf_token
from app.security.passwords import (
    normalize_email,
    password_hash_matches,
    password_policy_errors,
    valid_email,
)
from app.security.rbac import (
    ADMIN_SESSION_KEYS,
    API_OPERATOR,
    AUDITOR,
    COMMERCIAL_SESSION_KEYS,
    ORGANIZATION_ADMIN,
    ORGANIZATION_ROLES,
    PERMISSIONS,
    PLATFORM_ADMIN,
    PLATFORM_CONTEXT_KEY,
    READ_ONLY,
    ROLE_ALIASES,
    ROLE_PERMISSIONS,
    SECURITY_ANALYST,
    SECURITY_MANAGER,
    CommercialPrincipal,
    canonical_role,
    current_principal,
    is_platform_admin_role,
    permission_required,
    require_tenant_access,
    safe_next_url,
    tenant_scope,
)


EXPECTED_ROLE_PERMISSIONS = {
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


@pytest.fixture()
def app():
    security_app = Flask(__name__)
    security_app.config.update(
        TESTING=True,
        SECRET_KEY="rbac-core-test-secret",
        SQLALCHEMY_DATABASE_URI="sqlite://",
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        WTF_CSRF_ENABLED=True,
    )
    db.init_app(security_app)

    with security_app.app_context():
        db.create_all()
        yield security_app
        db.session.remove()
        db.drop_all()


def create_organization(name="Alpha", slug="alpha", *, is_active=True):
    organization = Organization(name=name, slug=slug, is_active=is_active)
    db.session.add(organization)
    db.session.flush()
    return organization


def create_organization_user(
    organization,
    *,
    role=SECURITY_ANALYST,
    is_active=True,
    auth_version=1,
    setup_status="active",
):
    user = OrganizationUser(
        organization_id=organization.id,
        full_name="Alex Analyst",
        email="alex@example.test",
        role=role,
        is_active=is_active,
        setup_status=setup_status,
        auth_version=auth_version,
    )
    user.set_password("ValidPassword1!")
    db.session.add(user)
    db.session.flush()
    return user


def principal_for(role, *, organization=None, selected_organization=None, principal_id=1):
    is_platform = role == PLATFORM_ADMIN
    return CommercialPrincipal(
        principal_type="platform_admin" if is_platform else "organization_user",
        id=principal_id,
        display_name="Test Principal",
        email="principal@example.test",
        role=role,
        organization_id=None if is_platform else organization.id,
        organization_name=None if is_platform else organization.name,
        permissions=ROLE_PERMISSIONS[role],
        selected_organization_id=(
            selected_organization.id if selected_organization is not None else None
        ),
        selected_organization_name=(
            selected_organization.name if selected_organization is not None else None
        ),
    )


def test_role_permission_matrix_is_exact_and_closed():
    assert ROLE_PERMISSIONS == EXPECTED_ROLE_PERMISSIONS
    assert ROLE_PERMISSIONS[PLATFORM_ADMIN] == PERMISSIONS
    assert ORGANIZATION_ROLES == (
        ORGANIZATION_ADMIN,
        SECURITY_MANAGER,
        SECURITY_ANALYST,
        AUDITOR,
        API_OPERATOR,
        READ_ONLY,
    )
    assert set(ROLE_PERMISSIONS) == {PLATFORM_ADMIN, *ORGANIZATION_ROLES}
    assert all(grants <= PERMISSIONS for grants in ROLE_PERMISSIONS.values())


def test_role_aliases_and_normalization_are_exact():
    assert ROLE_ALIASES == {"admin": PLATFORM_ADMIN, "analyst": SECURITY_ANALYST}
    assert canonical_role("  ADMIN ") == PLATFORM_ADMIN
    assert canonical_role("Analyst") == SECURITY_ANALYST
    assert canonical_role(" Security_Manager ") == SECURITY_MANAGER
    assert canonical_role(None) == ""
    assert is_platform_admin_role("admin") is True
    assert is_platform_admin_role("platform_admin") is True
    assert is_platform_admin_role(ORGANIZATION_ADMIN) is False


def test_active_organization_principal_uses_database_tenant_and_auth_version(app):
    organization = create_organization()
    user = create_organization_user(
        organization,
        role=" analyst ",
        auth_version=7,
    )
    db.session.commit()

    with app.test_request_context("/"):
        g.pop("commercial_principal", None)
        session.update(
            {
                "commercial_user_id": user.id,
                "commercial_auth_version": 7,
                "commercial_organization_id": organization.id + 1000,
                "commercial_email": "untrusted-session-value@example.test",
            }
        )
        principal = current_principal()

        assert principal is not None
        assert principal.principal_type == "organization_user"
        assert principal.id == user.id
        assert principal.role == SECURITY_ANALYST
        assert principal.organization_id == organization.id
        assert principal.tenant_id == organization.id
        assert principal.permissions == ROLE_PERMISSIONS[SECURITY_ANALYST]


@pytest.mark.parametrize(
    "failure",
    (
        "inactive_user",
        "inactive_organization",
        "missing_auth_version",
        "stale_auth_version",
        "invalid_role",
        "invitation_pending",
        "invalid_setup_status",
    ),
)
def test_invalid_organization_principal_is_rejected_and_session_is_cleared(app, failure):
    organization = create_organization(is_active=failure != "inactive_organization")
    user = create_organization_user(
        organization,
        role="unknown_role" if failure == "invalid_role" else SECURITY_ANALYST,
        is_active=failure != "inactive_user",
        auth_version=4,
        setup_status=(
            "invitation_pending"
            if failure == "invitation_pending"
            else "unknown"
            if failure == "invalid_setup_status"
            else "active"
        ),
    )
    db.session.commit()

    session_version = 3 if failure == "stale_auth_version" else 4
    with app.test_request_context("/"):
        g.pop("commercial_principal", None)
        session.update(
            {
                "commercial_user_id": user.id,
                "commercial_auth_version": session_version,
                "commercial_organization_id": organization.id,
                "commercial_email": user.email,
            }
        )
        if failure == "missing_auth_version":
            session.pop("commercial_auth_version")

        assert current_principal() is None
        assert all(key not in session for key in COMMERCIAL_SESSION_KEYS)


def test_platform_principal_supports_alias_selected_context_and_session_invalidation(app):
    organization = create_organization()
    admin = AdminUser(
        username="operator",
        email="operator@example.test",
        role="admin",
        is_active=True,
        auth_version=5,
    )
    admin.set_password("ValidPassword1!")
    db.session.add(admin)
    db.session.commit()

    with app.test_request_context("/"):
        g.pop("commercial_principal", None)
        session.update(
            {
                "admin_user_id": admin.id,
                "admin_username": admin.username,
                "admin_auth_version": 5,
                PLATFORM_CONTEXT_KEY: organization.id,
            }
        )
        principal = current_principal()

        assert principal is not None
        assert principal.is_platform_admin is True
        assert principal.role == PLATFORM_ADMIN
        assert principal.organization_id is None
        assert principal.selected_organization_id == organization.id
        assert principal.tenant_id == organization.id
        assert principal.permissions == PERMISSIONS

    with app.test_request_context("/"):
        g.pop("commercial_principal", None)
        session.update(
            {
                "admin_user_id": admin.id,
                "admin_auth_version": 5,
                PLATFORM_CONTEXT_KEY: organization.id + 1000,
            }
        )
        principal = current_principal()

        assert principal is not None
        assert principal.tenant_id is None
        assert PLATFORM_CONTEXT_KEY not in session

    organization.is_active = False
    db.session.commit()
    with app.test_request_context("/"):
        g.pop("commercial_principal", None)
        session.update(
            {
                "admin_user_id": admin.id,
                "admin_username": admin.username,
                "admin_auth_version": 5,
                PLATFORM_CONTEXT_KEY: organization.id,
            }
        )
        principal = current_principal()

        assert principal is not None
        assert principal.tenant_id is None
        assert PLATFORM_CONTEXT_KEY not in session

    organization.is_active = True
    db.session.commit()

    with app.test_request_context("/"):
        g.pop("commercial_principal", None)
        session.update(
            {
                "admin_user_id": admin.id,
                "admin_username": admin.username,
                "admin_auth_version": 4,
                PLATFORM_CONTEXT_KEY: organization.id,
            }
        )

        assert current_principal() is None
        assert all(key not in session for key in ADMIN_SESSION_KEYS)
        assert PLATFORM_CONTEXT_KEY not in session


def test_tenant_scope_filters_org_and_selected_platform_context(app):
    alpha = create_organization("Alpha", "alpha")
    beta = create_organization("Beta", "beta")
    db.session.add_all(
        [
            CommercialDetection(
                scan_id="alpha-scan",
                organization_id=alpha.id,
                media_type="audio",
                status="ANALYZED",
            ),
            CommercialDetection(
                scan_id="beta-scan",
                organization_id=beta.id,
                media_type="video",
                status="ANALYZED",
            ),
        ]
    )
    db.session.commit()

    organization_principal = principal_for(SECURITY_ANALYST, organization=alpha)
    selected_platform_principal = principal_for(
        PLATFORM_ADMIN,
        selected_organization=beta,
    )
    global_platform_principal = principal_for(PLATFORM_ADMIN)

    organization_scans = tenant_scope(
        CommercialDetection.query,
        CommercialDetection.organization_id,
        organization_principal,
    ).all()
    selected_platform_scans = tenant_scope(
        CommercialDetection.query,
        CommercialDetection.organization_id,
        selected_platform_principal,
    ).all()
    global_platform_scans = tenant_scope(
        CommercialDetection.query,
        CommercialDetection.organization_id,
        global_platform_principal,
    ).all()

    assert {scan.scan_id for scan in organization_scans} == {"alpha-scan"}
    assert {scan.scan_id for scan in selected_platform_scans} == {"beta-scan"}
    assert {scan.scan_id for scan in global_platform_scans} == {"alpha-scan", "beta-scan"}

    with app.test_request_context("/"):
        with pytest.raises(Unauthorized):
            tenant_scope(CommercialDetection.query, CommercialDetection.organization_id)


def test_require_tenant_access_uses_404_and_audits_cross_tenant_attempts(app):
    alpha = create_organization("Alpha", "alpha")
    beta = create_organization("Beta", "beta")
    db.session.commit()
    organization_principal = principal_for(
        SECURITY_ANALYST,
        organization=alpha,
        principal_id=42,
    )
    selected_platform_principal = principal_for(
        PLATFORM_ADMIN,
        selected_organization=alpha,
        principal_id=84,
    )
    global_platform_principal = principal_for(PLATFORM_ADMIN, principal_id=84)

    with app.test_request_context("/organizations", environ_base={"REMOTE_ADDR": "192.0.2.10"}):
        require_tenant_access(alpha.id, organization_principal)
        with pytest.raises(NotFound):
            require_tenant_access(beta.id, organization_principal)

    with app.test_request_context("/organizations", environ_base={"REMOTE_ADDR": "192.0.2.11"}):
        require_tenant_access(alpha.id, selected_platform_principal)
        with pytest.raises(NotFound):
            require_tenant_access(beta.id, selected_platform_principal)
        require_tenant_access(beta.id, global_platform_principal)

    events = CommercialAuditLog.query.order_by(CommercialAuditLog.id).all()
    assert len(events) == 2
    assert [event.event_type for event in events] == [
        "UNAUTHORIZED_ACCESS_ATTEMPT",
        "UNAUTHORIZED_ACCESS_ATTEMPT",
    ]
    assert [event.organization_id for event in events] == [alpha.id, alpha.id]
    assert [event.actor_type for event in events] == ["organization_user", "platform_admin"]
    assert [event.actor_id for event in events] == ["42", "84"]
    assert [event.resource_id for event in events] == [str(beta.id), str(beta.id)]
    assert [event.ip_address for event in events] == ["192.0.2.10", "192.0.2.11"]


def test_denied_tenant_access_rolls_back_unrelated_pending_writes(app):
    alpha = create_organization("Alpha", "alpha")
    beta = create_organization("Beta", "beta")
    db.session.commit()
    principal = principal_for(SECURITY_ANALYST, organization=alpha)

    beta.name = "Mutation that must not be committed"
    with app.test_request_context("/organizations"):
        with pytest.raises(NotFound):
            require_tenant_access(beta.id, principal)

    db.session.expire_all()
    assert db.session.get(Organization, beta.id).name == "Beta"
    assert CommercialAuditLog.query.one().event_type == "UNAUTHORIZED_ACCESS_ATTEMPT"


def test_safe_next_url_accepts_only_internal_absolute_paths(app):
    with app.test_request_context("/", base_url="https://deepshield.example"):
        assert safe_next_url("/security-center/detections?page=2") == (
            "/security-center/detections?page=2"
        )
        for unsafe_target in (
            "security-center",
            "//evil.example/path",
            "///evil.example/path",
            "https://deepshield.example/security-center",
            "http://deepshield.example/security-center",
            "/\\evil.example/path",
            "/%5cevil.example/path",
            "/%2f%2fevil.example/path",
            "/security-center%0d%0aX-Test: injected",
        ):
            assert safe_next_url(unsafe_target) is None


def test_sqlite_foreign_keys_and_case_insensitive_tenant_identity_are_enforced(app):
    alpha = create_organization("Alpha", "alpha")
    create_organization_user(alpha)
    db.session.commit()

    assert db.session.execute(text("PRAGMA foreign_keys")).scalar_one() == 1

    db.session.add(Organization(name="Duplicate Alpha", slug="ALPHA"))
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()

    duplicate_user = OrganizationUser(
        organization_id=alpha.id,
        full_name="Duplicate",
        email="ALEX@EXAMPLE.TEST",
        role=READ_ONLY,
        setup_status="active",
    )
    duplicate_user.set_password("ValidPassword1!")
    db.session.add(duplicate_user)
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()

    db.session.add(
        OrganizationUser(
            organization_id=999999,
            full_name="Orphan",
            email="orphan@example.test",
            role=READ_ONLY,
            setup_status="active",
        )
    )
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()


def test_permission_denial_returns_403_and_records_actor_scoped_audit(app, client):
    organization = create_organization()
    user = create_organization_user(organization, role=READ_ONLY, auth_version=2)
    db.session.commit()

    def credential_create_probe():
        return "created"

    app.add_url_rule(
        "/_test/credentials",
        endpoint="rbac_credential_create_probe",
        view_func=permission_required("api_credentials.create")(credential_create_probe),
        methods=["POST"],
    )
    with client.session_transaction() as browser_session:
        browser_session.update(
            {
                "commercial_user_id": user.id,
                "commercial_auth_version": 2,
                "commercial_organization_id": organization.id,
                "commercial_email": user.email,
            }
        )

    response = client.post("/_test/credentials")

    assert response.status_code == 403
    event = CommercialAuditLog.query.one()
    assert event.event_type == "UNAUTHORIZED_ACCESS_ATTEMPT"
    assert event.organization_id == organization.id
    assert event.actor_type == "organization_user"
    assert event.actor_id == str(user.id)
    assert event.resource_type == "route"
    assert event.resource_id == "rbac_credential_create_probe"


def test_password_policy_email_normalization_and_validation():
    assert normalize_email("  User@Example.COM  ") == "user@example.com"
    assert valid_email("  User@Example.COM  ") is True
    assert valid_email("missing-at.example.com") is False
    assert valid_email("user@example") is False
    assert valid_email("user @example.com") is False

    assert password_policy_errors("ValidPassword1!") == []
    assert password_policy_errors("") == [
        "Password must contain at least 12 characters.",
        "Password must include a lowercase letter.",
        "Password must include an uppercase letter.",
        "Password must include a number.",
        "Password must include a symbol.",
    ]
    assert password_policy_errors("Valid Password1") == [
        "Password must include a symbol."
    ]
    assert password_policy_errors("Aa1!" + "x" * 253) == [
        "Password must contain no more than 256 characters."
    ]
    valid_hash = AdminUser(
        username="hash-check",
        email="hash-check@example.test",
        role=PLATFORM_ADMIN,
    )
    valid_hash.set_password("ValidPassword1!")
    assert password_hash_matches(valid_hash.password_hash, "ValidPassword1!") is True
    assert password_hash_matches(valid_hash.password_hash, "incorrect") is False
    assert password_hash_matches(None, "incorrect") is False
    assert password_hash_matches("malformed-hash", "incorrect") is False


def test_password_replacement_invalidates_existing_sessions(app):
    organization = create_organization()
    user = create_organization_user(organization, auth_version=4)
    admin = AdminUser(
        username="password-admin",
        email="password-admin@example.test",
        role=PLATFORM_ADMIN,
        auth_version=7,
    )
    admin.set_password("InitialAdmin1!")
    db.session.add(admin)
    db.session.commit()

    user.set_password("ReplacementUser1!")
    admin.set_password("ReplacementAdmin1!")
    db.session.commit()

    assert user.auth_version == 5
    assert admin.auth_version == 8
    assert user.check_password("ReplacementUser1!") is True
    assert admin.check_password("ReplacementAdmin1!") is True


def test_csrf_enabled_rejects_missing_and_invalid_tokens_and_accepts_valid_token(app, client):
    app.config["WTF_CSRF_ENABLED"] = True

    def issue_csrf_token():
        return csrf_token()

    def csrf_write_probe():
        return "accepted"

    app.add_url_rule(
        "/_test/csrf-token",
        endpoint="rbac_issue_csrf_token",
        view_func=issue_csrf_token,
        methods=["GET"],
    )
    app.add_url_rule(
        "/_test/csrf-write",
        endpoint="rbac_csrf_write_probe",
        view_func=csrf_protected(csrf_write_probe),
        methods=["POST"],
    )

    token_response = client.get("/_test/csrf-token")
    token = token_response.get_data(as_text=True)

    assert token_response.status_code == 200
    assert len(token) >= 32
    assert client.post("/_test/csrf-write").status_code == 400
    assert client.post(
        "/_test/csrf-write",
        data={"_csrf_token": "invalid-token"},
    ).status_code == 400
    assert client.post(
        "/_test/csrf-write",
        data={"_csrf_token": token},
    ).status_code == 200
    assert client.post(
        "/_test/csrf-write",
        headers={"X-CSRF-Token": token},
    ).status_code == 200
