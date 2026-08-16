from datetime import datetime, timezone

import pytest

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


@pytest.fixture()
def commercial_state(app):
    with app.app_context():
        admin = AdminUser(username="operator", email="operator@example.test", role="admin")
        admin.set_password("test-password")
        alpha = Organization(name="Alpha Bank", slug="alpha-bank")
        beta = Organization(name="Beta Credit", slug="beta-credit", is_active=False)
        db.session.add_all([admin, alpha, beta])
        db.session.flush()

        user = OrganizationUser(
            organization_id=alpha.id,
            full_name="Alpha Analyst",
            email="analyst@alpha.test",
            role="security_analyst",
            setup_status="active",
        )
        credential, raw_key = ApiCredential.issue(alpha.id, "production")
        audio = CommercialDetection(
            scan_id="scan-alpha-audio",
            organization_id=alpha.id,
            media_type="audio",
            status="COMPLETED",
            created_at=datetime(2026, 8, 15, 12, 0, tzinfo=timezone.utc),
        )
        video = CommercialDetection(
            scan_id="scan-beta-video",
            organization_id=beta.id,
            media_type="video",
            status="MODEL_NOT_AVAILABLE",
            created_at=datetime(2026, 8, 14, 12, 0, tzinfo=timezone.utc),
        )
        db.session.add_all([user, credential, audio, video])
        db.session.flush()
        db.session.add_all(
            [
                ModuleAnalysis(
                    detection_id=audio.id,
                    module_type="audio",
                    available=True,
                    status="COMPLETED",
                    outcome="deepfake",
                    confidence=0.91,
                    model_version="1.0",
                ),
                ModuleAnalysis(
                    detection_id=video.id,
                    module_type="video",
                    available=False,
                    status="MODEL_NOT_AVAILABLE",
                ),
                RiskAssessment(
                    detection_id=audio.id,
                    level="HIGH",
                    score=None,
                    status="EVALUATED",
                    strategy_version="rules-v1",
                ),
                RiskAssessment(
                    detection_id=video.id,
                    level=None,
                    score=None,
                    status="INSUFFICIENT_EVIDENCE",
                    strategy_version="rules-v1",
                ),
                CommercialAuditLog(
                    organization_id=alpha.id,
                    actor_type="api_credential",
                    actor_id=str(credential.id),
                    event_type="AUDIO_DETECTION_COMPLETED",
                    resource_type="detection",
                    resource_id=audio.scan_id,
                    ip_address="192.0.2.1",
                    created_at=datetime(2026, 8, 15, 12, 1, tzinfo=timezone.utc),
                ),
                CommercialAuditLog(
                    organization_id=beta.id,
                    actor_type="api_credential",
                    actor_id="9",
                    event_type="VIDEO_DETECTION_FAILED",
                    resource_type="detection",
                    resource_id=video.scan_id,
                    ip_address="192.0.2.2",
                    created_at=datetime(2026, 8, 14, 12, 1, tzinfo=timezone.utc),
                ),
                ModelVersion(
                    model_id="audio-svm",
                    model_name="Audio SVM",
                    model_type="audio",
                    version="1.0",
                    task="synthetic speech detection",
                    status="Candidate",
                    artifact_reference=(
                        "https://artifact-user:artifact-secret@example.test/model.joblib"
                        "?api_key=raw-artifact-key"
                    ),
                    validation_metrics={
                        "accuracy": 0.8,
                        "api_token": "raw-validation-token",
                        "notes": "token=raw-note-secret",
                    },
                    preprocessing_version="audio-features-v1",
                ),
            ]
        )
        db.session.commit()
        model_version_id = ModelVersion.query.filter_by(model_id="audio-svm").one().id
        return {
            "admin_id": admin.id,
            "alpha_organization_id": alpha.id,
            "audio_scan_id": audio.scan_id,
            "model_version_id": model_version_id,
            "raw_key": raw_key,
            "key_hash": credential.key_hash,
            "key_prefix": credential.key_prefix,
        }


@pytest.fixture()
def authenticated_client(client, commercial_state):
    with client.session_transaction() as flask_session:
        flask_session["admin_user_id"] = commercial_state["admin_id"]
        flask_session["admin_username"] = "operator"
        flask_session["admin_auth_version"] = 1
    return client


@pytest.fixture()
def rendered(monkeypatch):
    calls = []

    def capture(template_name, **context):
        calls.append((template_name, context))
        return f"rendered:{template_name}"

    monkeypatch.setattr(commercial_routes, "render_template", capture)
    return calls


def test_public_landing_remains_unauthenticated(client):
    response = client.get("/security-center/")

    assert response.status_code == 200
    assert b"DeepShield Security Center" in response.data


@pytest.mark.parametrize(
    "path",
    [
        "/security-center/overview",
        "/security-center/audio",
        "/security-center/video",
        "/security-center/identity",
        "/security-center/risk",
        "/security-center/detections",
        "/security-center/investigations",
        "/security-center/audit-logs",
        "/security-center/api-management",
        "/security-center/models",
        "/security-center/models/1",
        "/security-center/system-health",
        "/security-center/organizations",
        "/security-center/organizations/1",
        "/security-center/users",
        "/security-center/settings",
    ],
)
def test_operational_pages_require_a_commercial_identity(client, path):
    response = client.get(path)

    assert response.status_code == 302
    assert "/security-center/login" in response.headers["Location"]


@pytest.mark.parametrize(
    ("path", "template_name"),
    [
        ("/security-center/overview", "commercial/overview.html"),
        ("/security-center/audio", "commercial/audio.html"),
        ("/security-center/video", "commercial/video.html"),
        ("/security-center/identity", "commercial/identity.html"),
        ("/security-center/risk", "commercial/risk.html"),
        ("/security-center/detections", "commercial/detections.html"),
        ("/security-center/investigations", "commercial/investigations.html"),
        ("/security-center/audit-logs", "commercial/audit_logs.html"),
        ("/security-center/api-management", "commercial/api_management.html"),
        ("/security-center/models", "commercial/models.html"),
        ("/security-center/system-health", "commercial/system_health.html"),
        ("/security-center/organizations", "commercial/organizations.html"),
        ("/security-center/users", "commercial/users.html"),
        ("/security-center/settings", "commercial/settings.html"),
    ],
)
def test_authenticated_pages_use_enterprise_templates_and_shared_context(
    authenticated_client, rendered, path, template_name
):
    response = authenticated_client.get(path)

    assert response.status_code == 200
    actual_template, context = rendered[-1]
    assert actual_template == template_name
    assert context["environment_label"] == "Testing"
    assert context["current_admin"]["username"] == "operator"
    assert context["module_statuses"]["video"]["available"] is False


def test_detection_history_filters_real_rows_and_paginates(authenticated_client, rendered):
    response = authenticated_client.get(
        "/security-center/detections"
        "?q=Alpha&risk=high&media=audio&status=completed"
        "&classification=deepfake&date_from=2026-08-15&date_to=2026-08-15&per_page=1"
    )

    assert response.status_code == 200
    _, context = rendered[-1]
    assert context["detection_page"].total == 1
    assert context["detection_page"].per_page == 1
    assert [row["scan_id"] for row in context["detection_rows"]] == ["scan-alpha-audio"]
    assert context["detection_rows"][0]["risk_level"] == "HIGH"
    assert context["detection_rows"][0]["classification"] == "deepfake"


def test_detection_detail_contains_only_persisted_evidence(authenticated_client, rendered, commercial_state):
    response = authenticated_client.get(
        f"/security-center/detections/{commercial_state['audio_scan_id']}"
    )

    assert response.status_code == 200
    template_name, context = rendered[-1]
    assert template_name == "commercial/detection_detail.html"
    assert context["detection"].scan_id == "scan-alpha-audio"
    assert context["risk_assessment"].level == "HIGH"
    assert [item.module_type for item in context["module_analyses"]] == ["audio"]
    assert context["assigned_analyst"] is None
    assert {item.event_type for item in context["audit_events"]} == {
        "AUDIO_DETECTION_COMPLETED"
    }


def test_unknown_detection_returns_404(authenticated_client, rendered):
    assert authenticated_client.get("/security-center/detections/not-present").status_code == 404


def test_investigations_are_unavailable_while_rbac_controls_are_active(authenticated_client, rendered):
    authenticated_client.get("/security-center/investigations")
    _, investigations = rendered[-1]
    assert investigations["investigations_available"] is False

    authenticated_client.get("/security-center/users")
    _, users = rendered[-1]
    assert users["rbac_controls_available"] is True
    assert users["user_rows"][0]["email"] == "analyst@alpha.test"


def test_audit_filters_use_recorded_events_and_label_derivation(authenticated_client, rendered):
    response = authenticated_client.get(
        "/security-center/audit-logs?actor=api_credential&result=failure&date_from=2026-08-14&date_to=2026-08-14"
    )

    assert response.status_code == 200
    _, context = rendered[-1]
    assert context["audit_page"].total == 1
    assert context["audit_rows"][0]["event_type"] == "VIDEO_DETECTION_FAILED"
    assert context["audit_rows"][0]["result"] == "FAILURE"
    assert context["audit_result_is_derived"] is True


def test_api_management_exposes_masked_prefixes_not_credentials(
    authenticated_client, rendered, commercial_state
):
    response = authenticated_client.get("/security-center/api-management")

    assert response.status_code == 200
    _, context = rendered[-1]
    assert len(context["credentials"]) == 1
    assert context["credentials"][0]["masked_key"] == f"{commercial_state['key_prefix']}…"
    assert "key_hash" not in context["credentials"][0]
    assert "items" not in context["credential_page"]
    assert commercial_state["raw_key"] not in repr(context)
    assert commercial_state["key_hash"] not in repr(context)
    endpoint_pairs = {(item["method"], item["path"]) for item in context["endpoints"]}
    assert ("POST", "/api/v1/audio/detect") in endpoint_pairs
    assert ("GET", "/api/v1/detections") in endpoint_pairs


def test_management_views_report_real_empty_and_configured_state(authenticated_client, rendered):
    authenticated_client.get("/security-center/models?status=candidate")
    _, models = rendered[-1]
    assert models["model_page"]["total"] == 1
    assert models["model_rows"][0]["model_id"] == "audio-svm"
    assert "artifact_reference" not in models["model_rows"][0]
    assert models["configured_audio_artifact_present"] is False

    authenticated_client.get("/security-center/organizations?q=Alpha&status=active")
    _, organizations = rendered[-1]
    assert organizations["organization_page"].total == 1
    assert organizations["organization_rows"][0]["detection_count"] == 1

    authenticated_client.get("/security-center/settings")
    _, settings = rendered[-1]
    assert settings["settings_controls_available"] is False
    assert "SECRET_KEY" not in settings["safe_settings"]
    assert "SQLALCHEMY_DATABASE_URI" not in settings["safe_settings"]


def test_model_detail_sanitizes_registry_metadata_without_loading_artifacts(
    authenticated_client, rendered, commercial_state
):
    response = authenticated_client.get(
        f"/security-center/models/{commercial_state['model_version_id']}"
    )

    assert response.status_code == 200
    template_name, context = rendered[-1]
    assert template_name == "commercial/model_detail.html"
    assert context["model_version"]["model_id"] == "audio-svm"
    assert context["model_version"]["artifact_reference"] is None
    assert context["artifact_reference_redacted"] is True
    assert context["artifact_was_loaded"] is False
    assert context["validation_facts"]["metrics"] == {
        "accuracy": 0.8,
        "notes": "[REDACTED]",
    }
    rendered_context = repr(context)
    assert "artifact-secret" not in rendered_context
    assert "raw-artifact-key" not in rendered_context
    assert "raw-validation-token" not in rendered_context


def test_organization_detail_uses_real_counts_and_masked_credentials(
    authenticated_client, rendered, commercial_state
):
    response = authenticated_client.get(
        f"/security-center/organizations/{commercial_state['alpha_organization_id']}"
    )

    assert response.status_code == 200
    template_name, context = rendered[-1]
    assert template_name == "commercial/organization_detail.html"
    assert context["organization"].name == "Alpha Bank"
    assert len(context["organization_users"]) == 1
    organization_user = context["organization_users"][0]
    assert organization_user["email"] == "analyst@alpha.test"
    assert organization_user["role"] == "security_analyst"
    assert organization_user["is_active"] is True
    assert context["detection_summary"]["total"] == 1
    assert context["detection_summary"]["latest_activity"] is not None
    assert context["detection_summary"]["by_media_type"] == {"audio": 1}
    assert context["credential_summaries"][0]["masked_key"] == (
        f"{commercial_state['key_prefix']}…"
    )
    assert "key_hash" not in context["credential_summaries"][0]
    assert commercial_state["raw_key"] not in repr(context)
    assert commercial_state["key_hash"] not in repr(context)


@pytest.mark.parametrize(
    "path",
    [
        "/security-center/models/9999",
        "/security-center/organizations/9999",
    ],
)
def test_unknown_commercial_detail_records_return_404(authenticated_client, rendered, path):
    assert authenticated_client.get(path).status_code == 404


def test_all_commercial_templates_render_with_persisted_state(authenticated_client):
    paths = (
        "/security-center/overview",
        "/security-center/audio",
        "/security-center/video",
        "/security-center/identity",
        "/security-center/risk",
        "/security-center/detections",
        "/security-center/investigations",
        "/security-center/audit-logs",
        "/security-center/api-management",
        "/security-center/models",
        "/security-center/system-health",
        "/security-center/organizations",
        "/security-center/users",
        "/security-center/settings",
    )

    for path in paths:
        response = authenticated_client.get(path)
        assert response.status_code == 200, path
        assert b"Multimodal Fraud Intelligence" in response.data
        assert b"Skip to main content" in response.data
