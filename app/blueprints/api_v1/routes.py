from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from flask import Blueprint, current_app, g, jsonify, request

from app.extensions import db
from app.models import ApiCredential, CommercialAuditLog, CommercialDetection, ModuleAnalysis, Organization, RiskAssessment
from app.services.face_verification import FaceVerificationService
from app.services.audio_detection import AudioDetectionService
from app.services.liveness import LivenessService
from app.services.risk_engine import RuleBasedRiskEngine
from app.services.video_detection import VideoDetectionService
from app.utils.file_validation import InvalidWavError, has_allowed_extension, has_mp4_signature, validate_wav_content

api_v1_bp = Blueprint("api_v1", __name__)


def api_key_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        raw = request.headers.get(current_app.config["API_KEY_HEADER"], "")
        prefix = raw[:12]
        candidates = (
            ApiCredential.query.filter_by(key_prefix=prefix, is_active=True).all()
            if raw
            else []
        )
        credential = next(
            (candidate for candidate in candidates if candidate.matches(raw)),
            None,
        )
        organization = (
            db.session.get(Organization, credential.organization_id)
            if credential is not None
            else None
        )
        if organization is None or not organization.is_active:
            return jsonify(error="UNAUTHORIZED"), 401
        credential.last_used_at = datetime.now(timezone.utc)
        db.session.commit()
        g.api_credential = credential
        g.organization_id = credential.organization_id
        return view(*args, **kwargs)
    return wrapped


def unavailable_scan(media_type, module_name, result):
    scan = CommercialDetection(scan_id=uuid4().hex, organization_id=g.organization_id, media_type=media_type, status=result.status)
    db.session.add(scan); db.session.flush()
    db.session.add(ModuleAnalysis(detection_id=scan.id, module_type=module_name, available=result.available, status=result.status, model_version=result.model_version))
    risk = RuleBasedRiskEngine().evaluate({module_name: result.to_dict()})
    db.session.add(RiskAssessment(detection_id=scan.id, level=risk.level, score=risk.score, status=risk.status, strategy_version=risk.strategy_version))
    db.session.add(CommercialAuditLog(organization_id=g.organization_id, actor_type="api_credential", actor_id=str(g.api_credential.id), event_type="SCAN_CREATED", resource_type="detection", resource_id=scan.scan_id, ip_address=request.remote_addr))
    db.session.commit()
    return jsonify(normalized(scan, {module_name: result.to_dict()}, risk)), 503


def normalized(scan, modules, risk):
    all_modules = {name: {"available": False, "status": "NOT_EXECUTED"} for name in ("audio", "video", "face_verification", "liveness")}
    all_modules.update(modules)
    return {"scan_id": scan.scan_id, "organization_id": scan.organization_id, "media_type": scan.media_type, "status": scan.status, "created_at": scan.created_at.isoformat(), "modules": all_modules, "risk": {"level": risk.level, "score": risk.score, "status": risk.status, "strategy_version": risk.strategy_version}, "models": {name: value.get("model_version") for name, value in all_modules.items()}}


def commercial_audit(event_type, resource_id=None):
    db.session.add(CommercialAuditLog(organization_id=g.organization_id, actor_type="api_credential", actor_id=str(g.api_credential.id), event_type=event_type, resource_type="detection" if resource_id else None, resource_id=resource_id, ip_address=request.remote_addr))


def reject_audio(error, detail, status_code):
    commercial_audit("AUDIO_DETECTION_REJECTED")
    db.session.commit()
    return jsonify(error=error, detail=detail), status_code


def persist_audio_result(result):
    scan = CommercialDetection(scan_id=uuid4().hex, organization_id=g.organization_id, media_type="audio", status=result.status)
    db.session.add(scan); db.session.flush()
    module = result.to_module_dict()
    db.session.add(ModuleAnalysis(detection_id=scan.id, module_type="audio", available=result.available, status=result.status, outcome=result.classification, confidence=result.confidence, model_version=result.model_version))
    risk = RuleBasedRiskEngine().evaluate({"audio": module})
    db.session.add(RiskAssessment(detection_id=scan.id, level=risk.level, score=risk.score, status=risk.status, strategy_version=risk.strategy_version))
    commercial_audit("AUDIO_DETECTION_COMPLETED" if result.available else "MODEL_NOT_AVAILABLE", scan.scan_id)
    db.session.commit()
    return scan, module, risk


@api_v1_bp.post("/video/detect")
@api_key_required
def video_detect():
    upload = request.files.get("video")
    if upload is None or not has_allowed_extension(upload.filename or "", current_app.config["ALLOWED_VIDEO_EXTENSIONS"]):
        return jsonify(error="INVALID_MEDIA", detail="An approved MP4 file is required."), 400
    header = upload.stream.read(12); upload.stream.seek(0)
    if not has_mp4_signature(header):
        return jsonify(error="INVALID_MEDIA", detail="File content is not a recognized MP4 container."), 400
    return unavailable_scan("video", "video", VideoDetectionService().analyze())


@api_v1_bp.post("/face/verify")
@api_key_required
def face_verify():
    return unavailable_scan("image", "face_verification", FaceVerificationService().verify())


@api_v1_bp.post("/liveness/check")
@api_key_required
def liveness_check():
    return unavailable_scan("image", "liveness", LivenessService().check())


@api_v1_bp.get("/detections/<scan_id>")
@api_key_required
def detection(scan_id):
    scan = CommercialDetection.query.filter_by(scan_id=scan_id, organization_id=g.organization_id).first()
    if scan is None: return jsonify(error="NOT_FOUND"), 404
    analyses = ModuleAnalysis.query.filter_by(detection_id=scan.id).all()
    assessment = RiskAssessment.query.filter_by(detection_id=scan.id).one()
    modules = {item.module_type: {"available": item.available, "status": item.status, "classification": item.outcome, "outcome": item.outcome, "confidence": item.confidence, "model_version": item.model_version} for item in analyses}
    return jsonify(normalized(scan, modules, assessment))


@api_v1_bp.get("/detections")
@api_key_required
def detections():
    scans = CommercialDetection.query.filter_by(organization_id=g.organization_id).order_by(CommercialDetection.created_at.desc()).limit(100).all()
    return jsonify(items=[{"scan_id": item.scan_id, "media_type": item.media_type, "status": item.status, "created_at": item.created_at.isoformat()} for item in scans])


@api_v1_bp.post("/audio/detect")
@api_key_required
def audio_detect():
    commercial_audit("AUDIO_DETECTION_REQUESTED")
    db.session.commit()
    if request.content_length and request.content_length > current_app.config["AUDIO_MAX_CONTENT_LENGTH"]:
        return reject_audio("FILE_TOO_LARGE", "Audio upload exceeds the configured size limit.", 413)
    upload = request.files.get("audio")
    if upload is None or not upload.filename:
        return reject_audio("MISSING_AUDIO", "Multipart field 'audio' is required.", 400)
    if not has_allowed_extension(upload.filename, current_app.config["ALLOWED_AUDIO_EXTENSIONS"]):
        return reject_audio("UNSUPPORTED_MEDIA_TYPE", "Only WAV audio is supported.", 415)

    temp_root = Path(current_app.config["COMMERCIAL_TEMP_FOLDER"])
    temp_root.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix="audio-", dir=temp_root) as temporary:
            source = Path(temporary) / f"{uuid4().hex}.wav"
            processed = Path(temporary) / "processed"
            upload.save(source)
            try:
                validate_wav_content(source)
            except InvalidWavError as exc:
                return reject_audio("INVALID_AUDIO", str(exc), 422)
            service = AudioDetectionService(current_app.config["MODEL_PATH"], processed)
            result = service.analyze(source)
            scan, module, risk = persist_audio_result(result)
            return jsonify(normalized(scan, {"audio": module}, risk)), 200 if result.available else 503
    except Exception:
        db.session.rollback()
        current_app.logger.exception("Commercial audio detection failed")
        try:
            commercial_audit("AUDIO_DETECTION_FAILED")
            db.session.commit()
        except Exception:
            db.session.rollback()
            current_app.logger.exception("Commercial audio failure audit could not be stored")
        return jsonify(error="AUDIO_DETECTION_FAILED", detail="Audio analysis could not be completed."), 500


@api_v1_bp.post("/risk/assess")
@api_key_required
def risk_assess():
    evidence = request.get_json(silent=True) or {}
    result = RuleBasedRiskEngine().evaluate(evidence.get("modules", {}))
    return jsonify(level=result.level, score=result.score, status=result.status, strategy_version=result.strategy_version)
