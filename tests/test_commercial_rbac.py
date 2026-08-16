from __future__ import annotations

from datetime import datetime, timezone
import re

import pytest
from flask import g
from werkzeug.security import generate_password_hash

from app.blueprints.commercial import routes as commercial_routes
from app.extensions import db
from app.models import (
    AdminUser,
    ApiCredential,
    CommercialAuditLog,
    CommercialDetection,
    ModelVersion,
    ModuleAnalysis,
    Organization,
    OrganizationUser,
    RiskAssessment,
)
from app.security.csrf import CSRF_SESSION_KEY
from app.security.passwords import password_policy_errors
from app.security.rbac import (
    API_OPERATOR,
    AUDITOR,
    ORGANIZATION_ADMIN,
    ORGANIZATION_ROLES,
    PLATFORM_ADMIN,
    PLATFORM_CONTEXT_KEY,
    READ_ONLY,
    ROLE_PERMISSIONS,
    SECURITY_ANALYST,
    SECURITY_MANAGER,
)


PASSWORD = "ValidPassword1!"
SETUP_PASSWORD = "TemporaryPass1!"
GENERIC_LOGIN_ERROR = "Unable to sign in with those credentials."


@pytest.fixture()
def rbac_state(app):
    active_password_hash = generate_password_hash(PASSWORD)
    setup_password_hash = generate_password_hash(SETUP_PASSWORD)
    alpha = Organization(name="Alpha Bank", slug="alpha-bank", is_active=True)
    beta = Organization(name="Beta Credit", slug="beta-credit", is_active=True)
    dormant = Organization(name="Dormant Finance", slug="dormant-finance", is_active=False)
    db.session.add_all([alpha, beta, dormant])
    db.session.flush()

    users: dict[tuple[str, str], int] = {}
    for tenant_name, organization in (("alpha", alpha), ("beta", beta)):
        for role in ORGANIZATION_ROLES:
            user = OrganizationUser(
                organization_id=organization.id,
                full_name=f"{tenant_name.title()} {role.replace('_', ' ').title()}",
                email=f"{role}@{tenant_name}.test",
                role=role,
                is_active=True,
                setup_status="active",
                password_hash=active_password_hash,
            )
            db.session.add(user)
            db.session.flush()
            users[(tenant_name, role)] = user.id

    disabled_user = OrganizationUser(
        organization_id=alpha.id,
        full_name="Disabled Alpha User",
        email="disabled@alpha.test",
        role=READ_ONLY,
        is_active=False,
        setup_status="active",
        password_hash=active_password_hash,
    )
    setup_user = OrganizationUser(
        organization_id=alpha.id,
        full_name="Setup Alpha User",
        email="setup@alpha.test",
        role=READ_ONLY,
        is_active=True,
        setup_status="setup_required",
        password_hash=setup_password_hash,
    )
    dormant_user = OrganizationUser(
        organization_id=dormant.id,
        full_name="Dormant Organization User",
        email="user@dormant.test",
        role=ORGANIZATION_ADMIN,
        is_active=True,
        setup_status="active",
        password_hash=active_password_hash,
    )

    platform_admin = AdminUser(
        username="platform-operator",
        email="platform@example.test",
        role=PLATFORM_ADMIN,
        is_active=True,
        password_hash=active_password_hash,
    )
    db.session.add_all([disabled_user, setup_user, dormant_user, platform_admin])
    db.session.flush()

    alpha_detection = CommercialDetection(
        scan_id="alpha-scan",
        organization_id=alpha.id,
        media_type="audio",
        status="COMPLETED",
        created_at=datetime(2026, 8, 15, 10, 0, tzinfo=timezone.utc),
    )
    beta_detection = CommercialDetection(
        scan_id="beta-scan",
        organization_id=beta.id,
        media_type="video",
        status="COMPLETED",
        created_at=datetime(2026, 8, 15, 11, 0, tzinfo=timezone.utc),
    )
    db.session.add_all([alpha_detection, beta_detection])
    db.session.flush()
    db.session.add_all(
        [
            ModuleAnalysis(
                detection_id=alpha_detection.id,
                module_type="audio",
                available=True,
                status="COMPLETED",
                outcome="synthetic",
                confidence=0.91,
                model_version="1.0",
            ),
            ModuleAnalysis(
                detection_id=beta_detection.id,
                module_type="video",
                available=True,
                status="COMPLETED",
                outcome="authentic",
                confidence=0.88,
                model_version="1.0",
            ),
            RiskAssessment(
                detection_id=alpha_detection.id,
                level="HIGH",
                score=0.9,
                status="EVALUATED",
                strategy_version="rules-v1",
            ),
            RiskAssessment(
                detection_id=beta_detection.id,
                level="LOW",
                score=0.1,
                status="EVALUATED",
                strategy_version="rules-v1",
            ),
        ]
    )

    alpha_credential, alpha_raw_key = ApiCredential.issue(alpha.id, "Alpha production")
    beta_credential, beta_raw_key = ApiCredential.issue(beta.id, "Beta production")
    db.session.add_all([alpha_credential, beta_credential])
    db.session.flush()
    db.session.add_all(
        [
            CommercialAuditLog(
                organization_id=alpha.id,
                actor_type="system",
                actor_id="alpha-system",
                event_type="ALPHA_SEEDED_EVENT",
                resource_type="detection",
                resource_id=alpha_detection.scan_id,
            ),
            CommercialAuditLog(
                organization_id=beta.id,
                actor_type="system",
                actor_id="beta-system",
                event_type="BETA_SEEDED_EVENT",
                resource_type="detection",
                resource_id=beta_detection.scan_id,
            ),
            ModelVersion(
                model_id="shared-audio-model",
                model_name="Shared Audio Model",
                model_type="audio",
                version="1.0",
                task="synthetic speech detection",
                status="ACTIVE",
                validation_metrics={"accuracy": 0.91},
                preprocessing_version="features-v1",
            ),
        ]
    )
    db.session.commit()

    return {
        "organizations": {"alpha": alpha.id, "beta": beta.id, "dormant": dormant.id},
        "users": users,
        "disabled_user_id": disabled_user.id,
        "setup_user_id": setup_user.id,
        "dormant_user_id": dormant_user.id,
        "platform_admin_id": platform_admin.id,
        "detections": {"alpha": alpha_detection.scan_id, "beta": beta_detection.scan_id},
        "credentials": {"alpha": alpha_credential.id, "beta": beta_credential.id},
        "raw_keys": {"alpha": alpha_raw_key, "beta": beta_raw_key},
    }


@pytest.fixture()
def captured_templates(monkeypatch):
    calls = []

    def capture(template_name, **context):
        calls.append((template_name, context))
        return f"rendered:{template_name}"

    monkeypatch.setattr(commercial_routes, "render_template", capture)
    return calls


def _user(state, tenant: str, role: str) -> OrganizationUser:
    return db.session.get(OrganizationUser, state["users"][(tenant, role)])


def _set_organization_identity(client, state, tenant: str, role: str):
    user = _user(state, tenant, role)
    with client.session_transaction() as browser_session:
        browser_session.clear()
        browser_session["commercial_user_id"] = user.id
        browser_session["commercial_auth_version"] = user.auth_version
    g.pop("commercial_principal", None)
    return user


def _set_platform_identity(client, state):
    admin = db.session.get(AdminUser, state["platform_admin_id"])
    with client.session_transaction() as browser_session:
        browser_session.clear()
        browser_session["admin_user_id"] = admin.id
        browser_session["admin_username"] = admin.username
        browser_session["admin_auth_version"] = admin.auth_version
    g.pop("commercial_principal", None)
    return admin


def _login(client, *, slug: str, email: str, password: str, next_url: str = ""):
    g.pop("commercial_principal", None)
    return client.post(
        "/security-center/login",
        data={
            "organization_slug": slug,
            "email": email,
            "password": password,
            "next": next_url,
        },
    )


def _latest_context(calls, template_name: str):
    for actual_template, context in reversed(calls):
        if actual_template == template_name:
            return context
    raise AssertionError(f"Template was not rendered: {template_name}")


def _event_types(*, resource_type: str | None = None, resource_id: str | None = None):
    query = CommercialAuditLog.query
    if resource_type is not None:
        query = query.filter_by(resource_type=resource_type)
    if resource_id is not None:
        query = query.filter_by(resource_id=resource_id)
    return [event.event_type for event in query.order_by(CommercialAuditLog.id).all()]


def test_commercial_login_success_normalizes_email_and_uses_safe_next(client, rbac_state):
    user = _user(rbac_state, "alpha", AUDITOR)
    response = _login(
        client,
        slug="ALPHA-BANK",
        email=user.email.upper(),
        password=PASSWORD,
        next_url="/security-center/models",
    )

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/security-center/models")
    with client.session_transaction() as browser_session:
        assert browser_session["commercial_user_id"] == user.id
        assert browser_session["commercial_auth_version"] == user.auth_version
        assert browser_session["_permanent"] is True
        assert "commercial_email" not in browser_session
        assert "commercial_organization_id" not in browser_session
    assert db.session.get(OrganizationUser, user.id).last_login_at is not None
    assert _event_types(resource_type="authentication") == ["COMMERCIAL_LOGIN_SUCCESS"]

    external_client = client.application.test_client()
    beta_user = _user(rbac_state, "beta", READ_ONLY)
    external = _login(
        external_client,
        slug="beta-credit",
        email=beta_user.email,
        password=PASSWORD,
        next_url="https://evil.example/collect",
    )
    assert external.status_code == 302
    assert external.headers["Location"].endswith("/security-center/overview")
    assert "evil.example" not in external.headers["Location"]


def test_login_failures_are_generic_audited_and_never_echo_password(client, rbac_state):
    wrong_password = _login(
        client,
        slug="alpha-bank",
        email=_user(rbac_state, "alpha", READ_ONLY).email,
        password="WrongPassword1!",
    )
    unknown_identity = _login(
        client.application.test_client(),
        slug="unknown-tenant",
        email="unknown@example.test",
        password="AnotherWrong1!",
    )

    assert wrong_password.status_code == unknown_identity.status_code == 401
    assert GENERIC_LOGIN_ERROR.encode() in wrong_password.data
    assert GENERIC_LOGIN_ERROR.encode() in unknown_identity.data
    assert b"WrongPassword1!" not in wrong_password.data
    assert b"AnotherWrong1!" not in unknown_identity.data
    failures = CommercialAuditLog.query.filter_by(event_type="COMMERCIAL_LOGIN_FAILED").all()
    assert len(failures) == 2
    assert all(event.actor_id is None for event in failures)
    assert all("WrongPassword" not in repr(event.__dict__) for event in failures)


def test_login_throttle_survives_cookie_clearing_and_audits_every_failure(
    app, client, rbac_state
):
    app.config.update(COMMERCIAL_LOGIN_MAX_ATTEMPTS=2, COMMERCIAL_LOGIN_LOCK_SECONDS=60)
    with commercial_routes._LOGIN_THROTTLE_LOCK:
        commercial_routes._LOGIN_THROTTLE_BUCKETS.clear()
    user = _user(rbac_state, "alpha", SECURITY_ANALYST)
    data = {
        "organization_slug": "alpha-bank",
        "email": user.email,
        "password": "WrongPassword1!",
    }

    first = client.post("/security-center/login", data=data)
    second = client.post("/security-center/login", data=data)
    fresh_cookie_jar = app.test_client()
    third = fresh_cookie_jar.post("/security-center/login", data=data)

    assert [first.status_code, second.status_code, third.status_code] == [401, 401, 429]
    assert all(GENERIC_LOGIN_ERROR.encode() in response.data for response in (first, second, third))
    assert CommercialAuditLog.query.filter_by(event_type="COMMERCIAL_LOGIN_FAILED").count() == 3


def test_logout_clears_identity_and_records_exact_event(client, rbac_state):
    user = _user(rbac_state, "alpha", READ_ONLY)
    assert _login(
        client,
        slug="alpha-bank",
        email=user.email,
        password=PASSWORD,
    ).status_code == 302

    session_cookie = client.get_cookie(client.application.config["SESSION_COOKIE_NAME"])
    assert session_cookie is not None
    prior_auth_version = user.auth_version
    response = client.post("/security-center/logout")

    assert response.status_code == 302
    assert response.headers["Location"].endswith("/security-center/login")
    with client.session_transaction() as browser_session:
        assert "commercial_user_id" not in browser_session
        assert "commercial_auth_version" not in browser_session
    g.pop("commercial_principal", None)
    assert client.get("/security-center/overview").status_code == 302
    db.session.refresh(user)
    assert user.auth_version == prior_auth_version + 1
    replay_client = client.application.test_client()
    replay_client.set_cookie(
        client.application.config["SESSION_COOKIE_NAME"],
        session_cookie.value,
    )
    g.pop("commercial_principal", None)
    assert replay_client.get("/security-center/overview").status_code == 302
    assert _event_types(resource_type="authentication") == [
        "COMMERCIAL_LOGIN_SUCCESS",
        "COMMERCIAL_LOGOUT",
    ]


def test_inactive_user_and_organization_are_rejected_with_generic_failures(client, rbac_state):
    disabled = db.session.get(OrganizationUser, rbac_state["disabled_user_id"])
    dormant = db.session.get(OrganizationUser, rbac_state["dormant_user_id"])

    disabled_response = _login(
        client,
        slug="alpha-bank",
        email=disabled.email,
        password=PASSWORD,
    )
    dormant_response = _login(
        client.application.test_client(),
        slug="dormant-finance",
        email=dormant.email,
        password=PASSWORD,
    )

    assert disabled_response.status_code == dormant_response.status_code == 401
    assert GENERIC_LOGIN_ERROR.encode() in disabled_response.data
    assert GENERIC_LOGIN_ERROR.encode() in dormant_response.data
    assert CommercialAuditLog.query.filter_by(event_type="COMMERCIAL_LOGIN_FAILED").count() == 2

    with client.session_transaction() as browser_session:
        browser_session.clear()
        browser_session["commercial_user_id"] = disabled.id
        browser_session["commercial_auth_version"] = disabled.auth_version
    g.pop("commercial_principal", None)
    assert client.get("/security-center/overview").status_code == 302
    with client.session_transaction() as browser_session:
        assert "commercial_user_id" not in browser_session


def test_setup_required_forces_password_change_and_rotates_auth_version(client, rbac_state):
    user = db.session.get(OrganizationUser, rbac_state["setup_user_id"])
    original_version = user.auth_version
    login_response = _login(
        client,
        slug="alpha-bank",
        email=user.email,
        password=SETUP_PASSWORD,
    )

    assert login_response.status_code == 302
    assert login_response.headers["Location"].endswith("/security-center/change-password")
    g.pop("commercial_principal", None)
    forced = client.get("/security-center/overview")
    assert forced.status_code == 302
    assert forced.headers["Location"].endswith("/security-center/change-password")

    changed = client.post(
        "/security-center/change-password",
        data={
            "current_password": SETUP_PASSWORD,
            "new_password": "NewValidPassword2@",
            "confirm_password": "NewValidPassword2@",
        },
    )

    assert changed.status_code == 302
    db.session.refresh(user)
    assert user.setup_status == "active"
    assert user.auth_version == original_version + 1
    assert user.check_password("NewValidPassword2@") is True
    assert user.check_password(SETUP_PASSWORD) is False
    with client.session_transaction() as browser_session:
        assert browser_session["commercial_auth_version"] == user.auth_version
    g.pop("commercial_principal", None)
    assert client.get("/security-center/overview").status_code == 200
    assert _event_types(resource_type="authentication") == ["COMMERCIAL_LOGIN_SUCCESS"]
    assert "COMMERCIAL_PASSWORD_CHANGED" in _event_types(resource_type="organization_user")


def test_stale_auth_version_invalidates_an_existing_session(client, rbac_state):
    user = _user(rbac_state, "alpha", READ_ONLY)
    assert _login(
        client,
        slug="alpha-bank",
        email=user.email,
        password=PASSWORD,
    ).status_code == 302
    user.invalidate_sessions()
    db.session.commit()
    g.pop("commercial_principal", None)

    response = client.get("/security-center/overview")

    assert response.status_code == 302
    assert "/security-center/login" in response.headers["Location"]
    with client.session_transaction() as browser_session:
        assert "commercial_user_id" not in browser_session
        assert "commercial_auth_version" not in browser_session


def test_role_route_allow_deny_matrix_for_all_roles_and_platform(client, rbac_state):
    alpha_scan = rbac_state["detections"]["alpha"]
    alpha_org = rbac_state["organizations"]["alpha"]
    routes = (
        ("/security-center/overview", "detections.view"),
        ("/security-center/audio", "detections.view"),
        ("/security-center/video", "detections.view"),
        ("/security-center/identity", "detections.view"),
        ("/security-center/risk", "detections.view"),
        ("/security-center/detections", "detections.view"),
        (f"/security-center/detections/{alpha_scan}", "detections.view"),
        ("/security-center/investigations", "investigations.view"),
        ("/security-center/audit-logs", "audit.view"),
        ("/security-center/api-management", "api_credentials.view"),
        ("/security-center/models", "models.view"),
        ("/security-center/system-health", "system_health.view"),
        ("/security-center/users", "users.view"),
        ("/security-center/settings", "settings.view"),
        ("/security-center/organizations", "platform_only"),
        (f"/security-center/organizations/{alpha_org}", "platform_only"),
    )

    for role in ORGANIZATION_ROLES:
        _set_organization_identity(client, rbac_state, "alpha", role)
        for path, required_permission in routes:
            g.pop("commercial_principal", None)
            response = client.get(path)
            expected = 200 if required_permission in ROLE_PERMISSIONS[role] else 403
            assert response.status_code == expected, (role, path, response.status_code)

    _set_platform_identity(client, rbac_state)
    for path, _ in routes:
        g.pop("commercial_principal", None)
        assert client.get(path).status_code == 200, (PLATFORM_ADMIN, path)


def test_tenant_lists_and_detection_details_never_expose_beta(
    client, rbac_state, captured_templates
):
    alpha_id = rbac_state["organizations"]["alpha"]
    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)

    assert client.get("/security-center/detections").status_code == 200
    detection_context = _latest_context(captured_templates, "commercial/detections.html")
    assert {row["organization_id"] for row in detection_context["detection_rows"]} == {alpha_id}
    assert {row["scan_id"] for row in detection_context["detection_rows"]} == {"alpha-scan"}

    assert client.get("/security-center/audit-logs").status_code == 200
    audit_context = _latest_context(captured_templates, "commercial/audit_logs.html")
    assert {row["organization_id"] for row in audit_context["audit_rows"]} == {alpha_id}
    assert "BETA_SEEDED_EVENT" not in {row["event_type"] for row in audit_context["audit_rows"]}

    assert client.get("/security-center/users").status_code == 200
    users_context = _latest_context(captured_templates, "commercial/users.html")
    assert {row["organization_id"] for row in users_context["user_rows"]} == {alpha_id}
    assert all("@beta.test" not in row["email"] for row in users_context["user_rows"])

    assert client.get("/security-center/api-management").status_code == 200
    api_context = _latest_context(captured_templates, "commercial/api_management.html")
    assert {row["organization_id"] for row in api_context["credentials"]} == {alpha_id}
    assert all("Beta" not in row["name"] for row in api_context["credentials"])

    own_detail = client.get("/security-center/detections/alpha-scan")
    assert own_detail.status_code == 200
    detail_context = _latest_context(captured_templates, "commercial/detection_detail.html")
    assert detail_context["detection"].organization_id == alpha_id
    g.pop("commercial_principal", None)
    assert client.get("/security-center/detections/beta-scan").status_code == 404


def test_cross_tenant_user_and_credential_mutations_are_404(client, rbac_state):
    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)
    beta_user = _user(rbac_state, "beta", READ_ONLY)
    beta_credential = db.session.get(ApiCredential, rbac_state["credentials"]["beta"])
    original_role = beta_user.role
    original_version = beta_user.auth_version

    role_response = client.post(
        f"/security-center/users/{beta_user.id}/role",
        data={"role": AUDITOR},
    )
    g.pop("commercial_principal", None)
    status_response = client.post(
        f"/security-center/users/{beta_user.id}/status",
        data={"status": "inactive"},
    )
    g.pop("commercial_principal", None)
    revoke_response = client.post(
        f"/security-center/api-management/credentials/{beta_credential.id}/revoke"
    )

    assert [role_response.status_code, status_response.status_code, revoke_response.status_code] == [
        404,
        404,
        404,
    ]
    db.session.refresh(beta_user)
    db.session.refresh(beta_credential)
    assert beta_user.role == original_role
    assert beta_user.auth_version == original_version
    assert beta_user.is_active is True
    assert beta_credential.is_active is True
    unauthorized = CommercialAuditLog.query.filter_by(
        event_type="UNAUTHORIZED_ACCESS_ATTEMPT"
    ).all()
    assert len(unauthorized) == 3
    assert all(event.organization_id == rbac_state["organizations"]["alpha"] for event in unauthorized)


def test_form_tampering_cannot_choose_tenant_or_assign_platform_admin(
    client, rbac_state, captured_templates
):
    alpha_id = rbac_state["organizations"]["alpha"]
    beta_id = rbac_state["organizations"]["beta"]
    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)

    created = client.post(
        "/security-center/users/create",
        data={
            "full_name": "Tenant Bound User",
            "email": "tenant-bound@example.test",
            "role": READ_ONLY,
            "organization_id": beta_id,
            "password": "AttackerSelected1!",
        },
    )
    assert created.status_code == 201
    tenant_bound_user = OrganizationUser.query.filter_by(email="tenant-bound@example.test").one()
    assert tenant_bound_user.organization_id == alpha_id
    assert tenant_bound_user.check_password("AttackerSelected1!") is False

    g.pop("commercial_principal", None)
    issued = client.post(
        "/security-center/api-management/credentials/create",
        data={"name": "Tenant Bound Key", "organization_id": beta_id},
    )
    assert issued.status_code == 201
    assert ApiCredential.query.filter_by(name="Tenant Bound Key").one().organization_id == alpha_id

    g.pop("commercial_principal", None)
    forbidden_create = client.post(
        "/security-center/users/create",
        data={
            "full_name": "Forbidden Platform User",
            "email": "forbidden-platform@example.test",
            "role": PLATFORM_ADMIN,
        },
    )
    assert forbidden_create.status_code == 400
    assert OrganizationUser.query.filter_by(email="forbidden-platform@example.test").first() is None

    target = _user(rbac_state, "alpha", READ_ONLY)
    for forged_role in (PLATFORM_ADMIN, "admin"):
        g.pop("commercial_principal", None)
        assert client.post(
            f"/security-center/users/{target.id}/role", data={"role": forged_role}
        ).status_code == 400
    db.session.refresh(target)
    assert target.role == READ_ONLY

    _set_platform_identity(client, rbac_state)
    no_context = client.post(
        "/security-center/users/create",
        data={
            "full_name": "Unscoped Platform Create",
            "email": "unscoped@example.test",
            "role": READ_ONLY,
            "organization_id": alpha_id,
        },
    )
    assert no_context.status_code == 400
    assert OrganizationUser.query.filter_by(email="unscoped@example.test").first() is None


def test_platform_global_and_audited_selected_context_scopes_operational_views(
    client, rbac_state, captured_templates
):
    alpha_id = rbac_state["organizations"]["alpha"]
    beta_id = rbac_state["organizations"]["beta"]
    _set_platform_identity(client, rbac_state)

    assert client.get("/security-center/detections").status_code == 200
    global_context = _latest_context(captured_templates, "commercial/detections.html")
    assert {row["organization_id"] for row in global_context["detection_rows"]} == {
        alpha_id,
        beta_id,
    }

    selected = client.post(f"/security-center/platform-context/{alpha_id}")
    assert selected.status_code == 302
    with client.session_transaction() as browser_session:
        assert browser_session[PLATFORM_CONTEXT_KEY] == alpha_id

    assert client.get("/security-center/detections").status_code == 200
    selected_detections = _latest_context(captured_templates, "commercial/detections.html")
    assert {row["organization_id"] for row in selected_detections["detection_rows"]} == {alpha_id}

    assert client.get("/security-center/users").status_code == 200
    selected_users = _latest_context(captured_templates, "commercial/users.html")
    assert {row["organization_id"] for row in selected_users["user_rows"]} == {alpha_id}

    assert client.get("/security-center/api-management").status_code == 200
    selected_api = _latest_context(captured_templates, "commercial/api_management.html")
    assert {row["organization_id"] for row in selected_api["credentials"]} == {alpha_id}

    assert client.get("/security-center/audit-logs").status_code == 200
    selected_audit = _latest_context(captured_templates, "commercial/audit_logs.html")
    assert {row["organization_id"] for row in selected_audit["audit_rows"]} == {alpha_id}

    assert client.get("/security-center/organizations").status_code == 200
    directory = _latest_context(captured_templates, "commercial/organizations.html")
    assert {row["id"] for row in directory["organization_rows"]} >= {alpha_id, beta_id}
    assert client.get(f"/security-center/organizations/{beta_id}").status_code == 200
    detail = _latest_context(captured_templates, "commercial/organization_detail.html")
    assert detail["organization"].id == beta_id

    cleared = client.post("/security-center/platform-context/clear")
    assert cleared.status_code == 302
    with client.session_transaction() as browser_session:
        assert PLATFORM_CONTEXT_KEY not in browser_session
    assert client.get("/security-center/detections").status_code == 200
    restored = _latest_context(captured_templates, "commercial/detections.html")
    assert {row["organization_id"] for row in restored["detection_rows"]} == {
        alpha_id,
        beta_id,
    }
    assert _event_types().count("PLATFORM_ORGANIZATION_CONTEXT_CHANGED") == 2


def test_user_creation_shows_one_time_secret_hashes_it_and_audits(
    client, rbac_state, captured_templates
):
    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)
    response = client.post(
        "/security-center/users/create",
        data={
            "full_name": "New Audit User",
            "email": "new-audit-user@alpha.test",
            "role": AUDITOR,
        },
    )

    assert response.status_code == 201
    assert response.headers["Cache-Control"].startswith("no-store")
    context = _latest_context(captured_templates, "commercial/user_created.html")
    temporary_password = context["temporary_password"]
    assert password_policy_errors(temporary_password) == []
    created = OrganizationUser.query.filter_by(email="new-audit-user@alpha.test").one()
    assert created.setup_status == "setup_required"
    assert created.check_password(temporary_password) is True
    assert created.password_hash != temporary_password
    assert temporary_password not in created.password_hash
    assert _event_types(resource_type="organization_user", resource_id=str(created.id)) == [
        "USER_CREATED",
        "MEMBERSHIP_CREATED",
    ]

    g.pop("commercial_principal", None)
    assert client.get("/security-center/users").status_code == 200
    users_context = _latest_context(captured_templates, "commercial/users.html")
    assert temporary_password not in repr(users_context["user_rows"])
    assert "password_hash" not in repr(users_context["user_rows"])
    assert temporary_password not in repr(
        CommercialAuditLog.query.filter_by(resource_id=str(created.id)).all()
    )


def test_role_and_status_changes_rotate_sessions_prevent_self_changes_and_audit(
    app, client, rbac_state
):
    admin = _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)
    target = _user(rbac_state, "alpha", READ_ONLY)
    original_version = target.auth_version
    target_client = app.test_client()
    with target_client.session_transaction() as browser_session:
        browser_session["commercial_user_id"] = target.id
        browser_session["commercial_auth_version"] = target.auth_version

    changed_role = client.post(
        f"/security-center/users/{target.id}/role",
        data={"role": AUDITOR},
    )
    assert changed_role.status_code == 302
    db.session.refresh(target)
    assert target.role == AUDITOR
    assert target.auth_version == original_version + 1
    g.pop("commercial_principal", None)
    assert target_client.get("/security-center/overview").status_code == 302

    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)
    disabled = client.post(
        f"/security-center/users/{target.id}/status",
        data={"status": "inactive"},
    )
    assert disabled.status_code == 302
    db.session.refresh(target)
    assert target.is_active is False
    assert target.auth_version == original_version + 2

    g.pop("commercial_principal", None)
    denied_login = _login(
        app.test_client(),
        slug="alpha-bank",
        email=target.email,
        password=PASSWORD,
    )
    assert denied_login.status_code == 401

    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)
    enabled = client.post(
        f"/security-center/users/{target.id}/status",
        data={"status": "active"},
    )
    assert enabled.status_code == 302
    db.session.refresh(target)
    assert target.is_active is True
    assert target.auth_version == original_version + 3

    self_version = admin.auth_version
    g.pop("commercial_principal", None)
    assert client.post(
        f"/security-center/users/{admin.id}/role", data={"role": AUDITOR}
    ).status_code == 400
    g.pop("commercial_principal", None)
    assert client.post(
        f"/security-center/users/{admin.id}/status", data={"status": "inactive"}
    ).status_code == 400
    db.session.refresh(admin)
    assert admin.role == ORGANIZATION_ADMIN
    assert admin.is_active is True
    assert admin.auth_version == self_version

    target_events = _event_types(resource_type="organization_user", resource_id=str(target.id))
    assert target_events == [
        "USER_ROLE_CHANGED",
        "USER_DISABLED",
        "MEMBERSHIP_DISABLED",
        "USER_ENABLED",
    ]


def test_api_credential_is_shown_once_hashed_revoked_and_audited(
    client, rbac_state, captured_templates
):
    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)
    issued = client.post(
        "/security-center/api-management/credentials/create",
        data={"name": "One Time Credential"},
    )

    assert issued.status_code == 201
    assert issued.headers["Cache-Control"].startswith("no-store")
    issued_context = _latest_context(captured_templates, "commercial/credential_issued.html")
    raw_api_key = issued_context["raw_api_key"]
    credential = ApiCredential.query.filter_by(name="One Time Credential").one()
    assert raw_api_key.startswith("ds_")
    assert credential.key_hash == ApiCredential.hash_key(raw_api_key)
    assert credential.key_hash != raw_api_key
    assert raw_api_key not in credential.key_hash
    assert _event_types(resource_type="api_credential", resource_id=str(credential.id)) == [
        "API_CREDENTIAL_CREATED"
    ]

    g.pop("commercial_principal", None)
    assert client.get("/security-center/api-management").status_code == 200
    management = _latest_context(captured_templates, "commercial/api_management.html")
    row = next(item for item in management["credentials"] if item["id"] == credential.id)
    assert row["masked_key"] == f"{credential.key_prefix}\u2026"
    assert raw_api_key not in repr(management)
    assert credential.key_hash not in repr(management)
    assert client.get(
        "/api/v1/detections", headers={"X-API-Key": raw_api_key}
    ).status_code == 200

    g.pop("commercial_principal", None)
    revoked = client.post(
        f"/security-center/api-management/credentials/{credential.id}/revoke"
    )
    assert revoked.status_code == 302
    db.session.refresh(credential)
    assert credential.is_active is False
    assert client.get(
        "/api/v1/detections", headers={"X-API-Key": raw_api_key}
    ).status_code == 401
    assert _event_types(resource_type="api_credential", resource_id=str(credential.id)) == [
        "API_CREDENTIAL_CREATED",
        "API_CREDENTIAL_REVOKED",
    ]


def test_permission_denial_records_exact_actor_scoped_audit(client, rbac_state):
    user = _set_organization_identity(client, rbac_state, "alpha", READ_ONLY)

    response = client.post(
        "/security-center/api-management/credentials/create",
        data={"name": "Forbidden credential"},
    )

    assert response.status_code == 403
    event = CommercialAuditLog.query.filter_by(event_type="UNAUTHORIZED_ACCESS_ATTEMPT").one()
    assert event.organization_id == rbac_state["organizations"]["alpha"]
    assert event.actor_type == "organization_user"
    assert event.actor_id == str(user.id)
    assert event.resource_type == "route"
    assert event.resource_id == "commercial.create_api_credential"
    assert ApiCredential.query.filter_by(name="Forbidden credential").first() is None


def test_navigation_links_follow_permissions_for_every_role_and_platform(client, rbac_state):
    link_requirements = {
        "/security-center/audio": "detections.view",
        "/security-center/video": "detections.view",
        "/security-center/identity": "detections.view",
        "/security-center/risk": "detections.view",
        "/security-center/detections": "detections.view",
        "/security-center/investigations": "investigations.view",
        "/security-center/audit-logs": "audit.view",
        "/security-center/api-management": "api_credentials.view",
        "/security-center/models": "models.view",
        "/security-center/system-health": "system_health.view",
        "/security-center/organizations": "organizations.view_all",
        "/security-center/users": "users.view",
        "/security-center/settings": "settings.view",
    }

    for role in ORGANIZATION_ROLES:
        _set_organization_identity(client, rbac_state, "alpha", role)
        response = client.get("/security-center/overview")
        assert response.status_code == 200
        navigation = re.search(
            r'<nav class="workspace-nav".*?</nav>',
            response.get_data(as_text=True),
            flags=re.DOTALL,
        )
        assert navigation is not None
        hrefs = set(re.findall(r'href="([^"?#]+)', navigation.group(0)))
        for path, permission in link_requirements.items():
            assert (path in hrefs) is (permission in ROLE_PERMISSIONS[role]), (role, path)

    _set_platform_identity(client, rbac_state)
    response = client.get("/security-center/overview")
    assert response.status_code == 200
    navigation = re.search(
        r'<nav class="workspace-nav".*?</nav>',
        response.get_data(as_text=True),
        flags=re.DOTALL,
    )
    assert navigation is not None
    hrefs = set(re.findall(r'href="([^"?#]+)', navigation.group(0)))
    assert set(link_requirements) <= hrefs


def test_csrf_enabled_browser_mutations_require_valid_token_but_api_does_not(
    app, client, rbac_state
):
    app.config["WTF_CSRF_ENABLED"] = True
    _set_organization_identity(client, rbac_state, "alpha", ORGANIZATION_ADMIN)
    assert client.get("/security-center/users").status_code == 200
    with client.session_transaction() as browser_session:
        token = browser_session[CSRF_SESSION_KEY]

    payload = {
        "full_name": "CSRF Protected User",
        "email": "csrf-protected@alpha.test",
        "role": READ_ONLY,
    }
    assert client.post("/security-center/users/create", data=payload).status_code == 400
    assert client.post(
        "/security-center/users/create",
        data={**payload, "_csrf_token": "invalid-token"},
    ).status_code == 400
    valid = client.post(
        "/security-center/users/create",
        data={**payload, "_csrf_token": token},
    )
    assert valid.status_code == 201
    assert OrganizationUser.query.filter_by(email="csrf-protected@alpha.test").one()

    login_client = app.test_client()
    g.pop("commercial_principal", None)
    assert login_client.post(
        "/security-center/login",
        data={
            "organization_slug": "alpha-bank",
            "email": _user(rbac_state, "alpha", READ_ONLY).email,
            "password": PASSWORD,
        },
    ).status_code == 400
    assert login_client.get("/security-center/login").status_code == 200
    with login_client.session_transaction() as login_session:
        login_token = login_session[CSRF_SESSION_KEY]
    g.pop("commercial_principal", None)
    assert login_client.post(
        "/security-center/login",
        data={
            "organization_slug": "alpha-bank",
            "email": _user(rbac_state, "alpha", READ_ONLY).email,
            "password": PASSWORD,
            "_csrf_token": login_token,
        },
    ).status_code == 302

    api_response = client.post(
        "/api/v1/risk/assess",
        headers={"X-API-Key": rbac_state["raw_keys"]["alpha"]},
        json={"modules": {}},
    )
    assert api_response.status_code == 200
