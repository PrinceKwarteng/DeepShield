from app.extensions import db
from app.models import AdminUser, AuditLog, DetectionResult


def create_admin(app, active=True):
    with app.app_context():
        user = AdminUser(username="securityadmin", email="admin@example.com", is_active=active)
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


def test_admin_dashboard_detection_detail_and_logout(app, client):
    create_admin(app)
    with app.app_context():
        item = DetectionResult(filename="example.wav", prediction="deepfake", confidence=.91, threat_level="high")
        db.session.add(item); db.session.commit(); item_id = item.id
    login(client)
    assert b"Total scans" in client.get("/admin/dashboard").data
    assert b"example.wav" in client.get("/admin/detections?q=example").data
    assert client.get(f"/admin/detections/{item_id}").status_code == 200
    assert client.post("/admin/logout").status_code == 302
    assert client.get("/admin/dashboard").status_code == 302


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
