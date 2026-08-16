from app.extensions import db
from app.models import AdminUser, AuditLog, DetectionResult, Organization, OrganizationUser


def create_admin(app, active=True, role="admin"):
    with app.app_context():
        user = AdminUser(
            username="securityadmin",
            email="admin@example.com",
            is_active=active,
            role=role,
        )
        user.set_password("SafePass123!")
        db.session.add(user)
        db.session.commit()
        return user.id


def login(client):
    return client.post("/admin/login", data={"username": "securityadmin", "password": "SafePass123!"})


def test_admin_login_and_protected_routes(app, client):
    create_admin(app)
    assert client.get("/admin/dashboard").status_code == 302
    assert client.get("/admin/login").status_code == 200
    assert login(client).status_code == 302
    for path in ("/admin/dashboard", "/admin/detections", "/admin/audit-logs", "/admin/models", "/admin/system"):
        assert client.get(path).status_code == 200
    with app.app_context():
        assert AuditLog.query.filter_by(event_type="ADMIN_LOGIN_SUCCESS").count() == 1


def test_failed_and_inactive_admin_login(app, client):
    create_admin(app, active=False)
    response = client.post("/admin/login", data={"username": "securityadmin", "password": "SafePass123!"})
    assert response.status_code == 401
    with app.app_context():
        assert AuditLog.query.filter_by(event_type="ADMIN_LOGIN_FAILED").count() == 1


def test_non_admin_role_cannot_authenticate_or_reuse_a_session(app, client):
    user_id = create_admin(app, role="read_only")

    assert login(client).status_code == 401
    with client.session_transaction() as flask_session:
        flask_session["admin_user_id"] = user_id
        flask_session["admin_username"] = "securityadmin"

    response = client.get("/security-center/overview")
    assert response.status_code == 302
    assert "/security-center/login" in response.headers["Location"]


def test_admin_login_rejects_external_next_redirect(app, client):
    create_admin(app)

    external = client.post(
        "/admin/login?next=https://attacker.example/path",
        data={"username": "securityadmin", "password": "SafePass123!"},
    )
    assert external.status_code == 302
    assert external.headers["Location"].endswith("/admin/dashboard")

    client.post("/admin/logout")
    internal = client.post(
        "/admin/login?next=/security-center/overview",
        data={"username": "securityadmin", "password": "SafePass123!"},
    )
    assert internal.headers["Location"].endswith("/security-center/overview")


def test_admin_dashboard_detection_detail_and_logout(app, client):
    create_admin(app)
    with app.app_context():
        item = DetectionResult(filename="example.wav", prediction="deepfake", confidence=.91, threat_level="high")
        db.session.add(item); db.session.commit(); item_id = item.id
    login(client)
    session_cookie = client.get_cookie(app.config["SESSION_COOKIE_NAME"])
    assert session_cookie is not None
    assert b"Total scans" in client.get("/admin/dashboard").data
    assert b"example.wav" in client.get("/admin/detections?q=example").data
    assert client.get(f"/admin/detections/{item_id}").status_code == 200
    assert client.post("/admin/logout").status_code == 302
    assert client.get("/admin/dashboard").status_code == 302
    replay_client = app.test_client()
    replay_client.set_cookie(app.config["SESSION_COOKIE_NAME"], session_cookie.value)
    assert replay_client.get("/admin/dashboard").status_code == 302


def test_admin_denial_preserves_an_unrelated_commercial_identity(app, client):
    with app.app_context():
        organization = Organization(name="Tenant", slug="tenant")
        db.session.add(organization)
        db.session.flush()
        user = OrganizationUser(
            organization_id=organization.id,
            full_name="Tenant Reader",
            email="reader@tenant.test",
            role="read_only",
            setup_status="active",
            auth_version=3,
        )
        user.set_password("SafePass123!")
        db.session.add(user)
        db.session.commit()
        user_id = user.id

    with client.session_transaction() as flask_session:
        flask_session["commercial_user_id"] = user_id
        flask_session["commercial_auth_version"] = 3

    assert client.get("/admin/dashboard").status_code == 302
    assert client.get("/security-center/overview").status_code == 200


def test_admin_password_is_hashed(app):
    admin_id = create_admin(app)
    with app.app_context():
        user = db.session.get(AdminUser, admin_id)
        assert user.password_hash != "SafePass123!"
        assert user.check_password("SafePass123!")


def test_create_admin_cli_hashes_password_and_rejects_duplicates(app):
    runner = app.test_cli_runner()
    result = runner.invoke(
        args=["create-admin"],
        input="cliadmin\ncli@example.com\nSafePass123!\nSafePass123!\n",
    )
    assert result.exit_code == 0
    assert "Administrator created." in result.output
    assert "SafePass123!" not in result.output
    with app.app_context():
        user = AdminUser.query.filter_by(username="cliadmin").one()
        assert user.password_hash != "SafePass123!"
        assert user.check_password("SafePass123!")
    duplicate = runner.invoke(
        args=["create-admin"],
        input="cliadmin\nother@example.com\nAnotherPass123!\nAnotherPass123!\n",
    )
    assert duplicate.exit_code != 0
    assert "already exists" in duplicate.output


def test_create_admin_cli_rejects_empty_credentials(app):
    runner = app.test_cli_runner()
    result = runner.invoke(args=["create-admin"], input="\n\n\n\n")
    assert result.exit_code != 0
    assert "Aborted" in result.output
