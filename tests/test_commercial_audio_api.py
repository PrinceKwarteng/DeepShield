from io import BytesIO

import joblib
import numpy as np
import soundfile as sf

from app.extensions import db
from app.models import ApiCredential, CommercialAuditLog, CommercialDetection, ModuleAnalysis, Organization, RiskAssessment


class CommercialAudioModel:
    classes_ = np.array(["real", "deepfake"])
    deepshield_metadata = {
        "model_id": "deepshield-audio-test",
        "model_version": "test-1",
        "feature_schema_version": "deepshield-classical-v1",
        "feature_count": 424,
    }

    def predict_proba(self, features):
        assert features.shape == (1, 424)
        return np.array([[0.03, 0.97]])


def issue_key(app, slug="audio-org"):
    with app.app_context():
        org = Organization(name=slug, slug=slug)
        db.session.add(org); db.session.flush()
        credential, raw = ApiCredential.issue(org.id, "audio-test")
        db.session.add(credential); db.session.commit()
        return raw, org.id


def wav_bytes():
    sample_rate = 16_000
    times = np.linspace(0, 1.0, sample_rate, endpoint=False)
    audio = (0.25 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
    buffer = BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV")
    buffer.seek(0)
    return buffer


def post_audio(client, key, content=None, filename="sample.wav"):
    return client.post("/api/v1/audio/detect", headers={"X-API-Key": key}, data={"audio": (content or wav_bytes(), filename)}, content_type="multipart/form-data")


def test_audio_api_requires_valid_key(client):
    assert client.post("/api/v1/audio/detect").status_code == 401
    assert client.post("/api/v1/audio/detect", headers={"X-API-Key": "ds_invalid"}).status_code == 401


def test_audio_api_rejects_missing_extension_and_invalid_content(app, client):
    key, _ = issue_key(app)
    assert client.post("/api/v1/audio/detect", headers={"X-API-Key": key}).status_code == 400
    assert post_audio(client, key, BytesIO(b"text"), "sample.mp3").status_code == 415
    response = post_audio(client, key, BytesIO(b"not a wav"))
    assert response.status_code == 422
    assert response.get_json()["error"] == "INVALID_AUDIO"
    with app.app_context():
        assert CommercialAuditLog.query.filter_by(event_type="AUDIO_DETECTION_REJECTED").count() == 3


def test_audio_api_persists_model_unavailable_without_fabrication(app, client, tmp_path):
    key, org_id = issue_key(app)
    app.config["MODEL_PATH"] = tmp_path / "missing.joblib"
    app.config["COMMERCIAL_TEMP_FOLDER"] = tmp_path / "commercial-temp"
    response = post_audio(client, key)
    assert response.status_code == 503
    body = response.get_json(); audio = body["modules"]["audio"]
    assert body["organization_id"] == org_id
    assert audio["available"] is False
    assert audio["status"] == "MODEL_NOT_AVAILABLE"
    assert audio["classification"] is None
    assert audio["confidence"] is None
    assert body["risk"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert not list(app.config["COMMERCIAL_TEMP_FOLDER"].iterdir())
    with app.app_context():
        assert CommercialDetection.query.one().organization_id == org_id
        assert ModuleAnalysis.query.one().available is False
        assert RiskAssessment.query.one().score is None
        assert CommercialAuditLog.query.filter_by(event_type="MODEL_NOT_AVAILABLE").count() == 1


def test_audio_api_runs_real_shared_pipeline_persists_risk_and_cleans_temp(app, client, tmp_path):
    key, org_id = issue_key(app)
    model_path = tmp_path / "audio-model.joblib"
    joblib.dump(CommercialAudioModel(), model_path)
    app.config["MODEL_PATH"] = model_path
    app.config["COMMERCIAL_TEMP_FOLDER"] = tmp_path / "commercial-temp"
    response = post_audio(client, key)
    assert response.status_code == 200
    body = response.get_json(); audio = body["modules"]["audio"]
    assert body["status"] == "COMPLETED"
    assert audio["classification"] == "deepfake"
    assert audio["confidence"] == 0.97
    assert audio["model_version"] == "test-1"
    assert audio["feature_schema"] == "deepshield-classical-v1"
    assert body["risk"] == {"level": "HIGH", "score": None, "status": "EVALUATED", "strategy_version": "rules-v1"}
    assert not list(app.config["COMMERCIAL_TEMP_FOLDER"].iterdir())
    with app.app_context():
        detection = CommercialDetection.query.one()
        module = ModuleAnalysis.query.one()
        assert detection.organization_id == org_id
        assert module.outcome == "deepfake" and module.confidence == 0.97
        assert CommercialAuditLog.query.filter_by(event_type="AUDIO_DETECTION_REQUESTED").count() == 1
        assert CommercialAuditLog.query.filter_by(event_type="AUDIO_DETECTION_COMPLETED").count() == 1


def test_audio_detection_tenant_isolation(app, client, tmp_path):
    alpha_key, alpha_id = issue_key(app, "audio-alpha")
    beta_key, _ = issue_key(app, "audio-beta")
    app.config["MODEL_PATH"] = tmp_path / "missing.joblib"
    created = post_audio(client, alpha_key).get_json()
    scan_id = created["scan_id"]
    assert created["organization_id"] == alpha_id
    assert client.get(f"/api/v1/detections/{scan_id}", headers={"X-API-Key": beta_key}).status_code == 404
    assert client.get(f"/api/v1/detections/{scan_id}", headers={"X-API-Key": alpha_key}).status_code == 200
