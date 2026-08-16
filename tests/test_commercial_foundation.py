from io import BytesIO

from app.extensions import db
from app.models import ApiCredential, CommercialAuditLog, CommercialDetection, Organization
from app.services.face_verification import FaceVerificationService
from app.services.liveness import LivenessService
from app.services.risk_engine import RuleBasedRiskEngine
from app.services.video_detection import VideoDetectionService


def issue_key(app, slug):
    with app.app_context():
        org = Organization(name=slug.title(), slug=slug)
        db.session.add(org); db.session.flush()
        credential, raw = ApiCredential.issue(org.id, "test")
        db.session.add(credential); db.session.commit()
        return raw, org.id


def mp4_bytes():
    return BytesIO(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20)


def test_unavailable_services_never_fabricate_results():
    for result in (VideoDetectionService().analyze(), FaceVerificationService().verify(), LivenessService().check()):
        assert result.available is False
        assert result.status == "MODEL_NOT_AVAILABLE"
        assert result.confidence is None
        assert result.outcome is None


def test_risk_engine_reports_insufficient_evidence_without_score():
    result = RuleBasedRiskEngine().evaluate({"video": VideoDetectionService().analyze().to_dict()})
    assert result.status == "INSUFFICIENT_EVIDENCE"
    assert result.level is None
    assert result.score is None
    assert result.strategy_version == "rules-v1"


def test_api_authentication_and_video_validation(app, client):
    assert client.post("/api/v1/video/detect").status_code == 401
    key, _ = issue_key(app, "alpha")
    response = client.post("/api/v1/video/detect", headers={"X-API-Key": key}, data={"video": (BytesIO(b"not-video"), "x.mp4")}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert response.get_json()["error"] == "INVALID_MEDIA"


def test_normalized_unavailable_result_is_persisted_and_audited(app, client):
    key, org_id = issue_key(app, "alpha")
    response = client.post("/api/v1/video/detect", headers={"X-API-Key": key}, data={"video": (mp4_bytes(), "x.mp4")}, content_type="multipart/form-data")
    assert response.status_code == 503
    body = response.get_json()
    assert body["organization_id"] == org_id
    assert body["modules"]["video"]["status"] == "MODEL_NOT_AVAILABLE"
    assert body["modules"]["video"]["available"] is False
    assert body["risk"]["score"] is None
    assert body["models"]["video"] is None
    with app.app_context():
        assert CommercialDetection.query.count() == 1
        assert CommercialAuditLog.query.filter_by(organization_id=org_id, event_type="SCAN_CREATED").count() == 1


def test_tenant_isolation_on_detection_lookup(app, client):
    alpha_key, _ = issue_key(app, "alpha")
    beta_key, _ = issue_key(app, "beta")
    created = client.post("/api/v1/video/detect", headers={"X-API-Key": alpha_key}, data={"video": (mp4_bytes(), "x.mp4")}, content_type="multipart/form-data").get_json()
    assert client.get(f"/api/v1/detections/{created['scan_id']}", headers={"X-API-Key": beta_key}).status_code == 404
    assert client.get(f"/api/v1/detections/{created['scan_id']}", headers={"X-API-Key": alpha_key}).status_code == 200


def test_security_center_and_headers(client):
    response = client.get("/security-center/")
    assert response.status_code == 200
    assert b"MODEL NOT AVAILABLE" in response.data
    assert response.headers["X-Content-Type-Options"] == "nosniff"
