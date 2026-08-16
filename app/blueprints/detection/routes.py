from pathlib import Path
from uuid import uuid4

from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from app.extensions import db
from app.models import AuditLog, DetectionResult
from app.security.csrf import csrf_protected
from app.services.audio_detection import AudioDetectionService
from app.utils.file_validation import is_allowed_audio_file

detection_bp = Blueprint("detection", __name__)


@detection_bp.get("/")
def upload_form():
    return render_template(
        "detect.html",
        model_available=Path(current_app.config["MODEL_PATH"]).is_file(),
    )


@detection_bp.post("/")
@csrf_protected
def analyze_audio():
    audio_file = request.files.get("audio_file")
    if not isinstance(audio_file, FileStorage) or audio_file.filename == "":
        current_app.logger.warning("Audio analysis rejected: missing file")
        flash("Please select an audio file.", "error")
        db.session.add(AuditLog(event_type="INVALID_AUDIO_UPLOAD", description="Audio analysis rejected: missing file.", ip_address=request.remote_addr)); db.session.commit()
        return redirect(url_for("detection.upload_form"))

    if not is_allowed_audio_file(
        audio_file.filename,
        current_app.config["ALLOWED_AUDIO_EXTENSIONS"],
    ):
        current_app.logger.warning(
            "Audio analysis rejected: unsupported extension for %s",
            audio_file.filename,
        )
        flash("Unsupported file type. Upload a WAV audio file.", "error")
        db.session.add(AuditLog(event_type="INVALID_AUDIO_UPLOAD", description="Audio analysis rejected: unsupported file type.", ip_address=request.remote_addr)); db.session.commit()
        return redirect(url_for("detection.upload_form"))

    upload_path = save_upload(audio_file)
    current_app.logger.info("Saved audio upload to %s", upload_path)
    service = AudioDetectionService(
        model_path=current_app.config["MODEL_PATH"],
        processed_upload_folder=current_app.config["PROCESSED_UPLOAD_FOLDER"],
    )
    try:
        analysis = service.analyze(upload_path)
    except Exception:
        db.session.add(AuditLog(event_type="AUDIO_PROCESSING_ERROR", description="Audio analysis failed before a result was stored.", ip_address=request.remote_addr)); db.session.commit()
        current_app.logger.exception("Audio analysis failed")
        flash("Audio analysis could not be completed.", "error")
        return redirect(url_for("detection.upload_form"))
    current_app.logger.info(
        "Detection completed for %s: label=%s confidence=%.4f model_loaded=%s processed=%s",
        upload_path.name,
        analysis.classification or "needs_training",
        analysis.confidence or 0.0,
        analysis.available,
        analysis.processed_audio_path,
    )

    detection_result = DetectionResult(
        filename=upload_path.name,
        prediction=analysis.classification or "needs_training",
        confidence=analysis.confidence or 0.0,
        threat_level="high" if analysis.classification == "deepfake" else "low" if analysis.classification == "real" else "unknown",
        model_version=analysis.model_version,
        scan_id=uuid4().hex,
    )
    db.session.add(detection_result)
    db.session.add(AuditLog(event_type="DETECTION_COMPLETED", description=f"Detection result stored for scan {detection_result.scan_id}.", ip_address=request.remote_addr))
    db.session.commit()

    return render_template(
        "result.html",
        result=detection_result,
        model_loaded=analysis.available,
    )


def save_upload(audio_file: FileStorage) -> Path:
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)

    original_name = secure_filename(audio_file.filename or "audio")
    destination = upload_dir / f"{uuid4().hex}_{original_name}"
    audio_file.save(destination)
    return destination
