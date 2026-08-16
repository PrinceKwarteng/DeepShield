"""Administrator-facing commercial security-center views backed by real state."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from flask import Blueprint, current_app, render_template, request, session
from sqlalchemy import and_, func, not_, or_, select

from app.blueprints.admin.routes import login_required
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
from app.services.face_verification import FaceVerificationService
from app.services.liveness import LivenessService
from app.services.risk_engine import RuleBasedRiskEngine
from app.services.video_detection import VideoDetectionService

commercial_bp = Blueprint("commercial", __name__)

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
DEPLOYED_MODEL_STATUSES = {"ACTIVE", "DEPLOYED", "PRODUCTION"}
FAILURE_EVENT_MARKERS = ("FAILED", "REJECTED", "DENIED", "ERROR")
SUCCESS_EVENT_MARKERS = ("SUCCESS", "COMPLETED", "CREATED")
SENSITIVE_FIELD_MARKERS = (
    "secret",
    "password",
    "token",
    "api_key",
    "apikey",
    "credential",
    "private_key",
)


def _environment_label() -> str:
    configured = current_app.config.get("ENVIRONMENT_LABEL")
    if configured:
        return str(configured)
    if current_app.testing:
        return "Testing"
    if current_app.debug:
        return "Development"
    return "Production"


def _current_admin() -> dict | None:
    admin_id = session.get("admin_user_id")
    user = db.session.get(AdminUser, admin_id) if admin_id is not None else None
    if user is None:
        return None
    return {"id": user.id, "username": user.username, "email": user.email, "role": user.role}


def _pagination_args(default_per_page: int = DEFAULT_PAGE_SIZE) -> tuple[int, int]:
    page = max(request.args.get("page", 1, type=int) or 1, 1)
    per_page = request.args.get("per_page", default_per_page, type=int)
    return page, min(max(per_page or default_per_page, 1), MAX_PAGE_SIZE)


def _pagination_metadata(pagination) -> dict:
    """Expose navigation state without leaking the page's underlying ORM items."""

    return {
        "page": pagination.page,
        "pages": pagination.pages,
        "per_page": pagination.per_page,
        "total": pagination.total,
        "has_prev": pagination.has_prev,
        "has_next": pagination.has_next,
        "prev_num": pagination.prev_num,
        "next_num": pagination.next_num,
    }


def _parse_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _apply_date_range(query, column, date_from: str, date_to: str):
    parsed_from = _parse_date(date_from)
    parsed_to = _parse_date(date_to)
    if parsed_from:
        query = query.filter(column >= datetime.combine(parsed_from, time.min))
    if parsed_to:
        query = query.filter(column < datetime.combine(parsed_to + timedelta(days=1), time.min))
    return query


def _database_available() -> bool:
    try:
        db.session.execute(db.text("SELECT 1"))
        return True
    except Exception:
        db.session.rollback()
        return False


def _safe_validation_value(value):
    """Remove secret-shaped fields from registry JSON before template rendering."""

    if isinstance(value, dict):
        return {
            str(key): _safe_validation_value(item)
            for key, item in value.items()
            if not any(marker in str(key).lower() for marker in SENSITIVE_FIELD_MARKERS)
        }
    if isinstance(value, list):
        return [_safe_validation_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_safe_validation_value(item) for item in value)
    if isinstance(value, str):
        return "[REDACTED]" if any(marker in value.lower() for marker in SENSITIVE_FIELD_MARKERS) else value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)


def _safe_artifact_reference(reference: str | None) -> tuple[str | None, bool]:
    """Return an inert display reference, never artifact bytes or credentialed URLs."""

    if not reference:
        return None, False
    normalized = reference.strip()
    lowered = normalized.lower()
    if any(marker in lowered for marker in SENSITIVE_FIELD_MARKERS):
        return None, True
    if "@" in normalized or "?" in normalized or "#" in normalized:
        return None, True
    path = Path(normalized)
    if path.is_absolute() or normalized.startswith(("./", "../", ".\\", "..\\")):
        return path.name or None, True
    return normalized, False


def _registered_models() -> tuple[dict[str, ModelVersion], dict[str, ModelVersion]]:
    latest: dict[str, ModelVersion] = {}
    deployed: dict[str, ModelVersion] = {}
    for model in ModelVersion.query.order_by(
        ModelVersion.created_at.desc(), ModelVersion.id.desc()
    ).all():
        key = model.model_type.strip().lower()
        latest.setdefault(key, model)
    for model in ModelVersion.query.order_by(
        ModelVersion.deployed_at.desc(), ModelVersion.created_at.desc(), ModelVersion.id.desc()
    ).all():
        key = model.model_type.strip().lower()
        if model.status.upper() in DEPLOYED_MODEL_STATUSES:
            deployed.setdefault(key, model)
    return latest, deployed


def _last_module_activity() -> dict[str, datetime]:
    rows = (
        db.session.query(ModuleAnalysis.module_type, func.max(CommercialDetection.created_at))
        .join(CommercialDetection, CommercialDetection.id == ModuleAnalysis.detection_id)
        .group_by(ModuleAnalysis.module_type)
        .all()
    )
    return dict(rows)


def _module_statuses() -> dict[str, dict]:
    """Use service contracts, registry records, and the configured artifact path."""

    latest, deployed = _registered_models()
    activity = _last_module_activity()
    audio_artifact = Path(current_app.config["MODEL_PATH"])
    audio_model = deployed.get("audio") or latest.get("audio")
    if not audio_artifact.is_file():
        audio_status, audio_available = "MODEL REQUIRED", False
        audio_detail = "No model artifact is configured at the production model location."
    elif "audio" not in deployed:
        audio_status, audio_available = "ARTIFACT PRESENT", False
        audio_detail = "A runtime artifact exists, but no active audio deployment is recorded."
    else:
        audio_status, audio_available = "CONFIGURED", True
        audio_detail = "An artifact and active registry deployment are present; loadability is verified only during inference."

    statuses = {
        "audio": {
            "label": "Audio Security",
            "status": audio_status,
            "available": audio_available,
            "model": audio_model.model_name if audio_model else None,
            "version": audio_model.version if audio_model else None,
            "last_activity": activity.get("audio"),
            "detail": audio_detail,
        }
    }
    service_states = {
        "video": ("Video Security", VideoDetectionService().analyze()),
        "face_verification": ("Face Verification", FaceVerificationService().verify()),
        "liveness": ("Liveness Detection", LivenessService().check()),
    }
    for module_type, (label, result) in service_states.items():
        model = deployed.get(module_type) or latest.get(module_type)
        statuses[module_type] = {
            "label": label,
            "status": "OPERATIONAL" if result.available else "UNAVAILABLE",
            "available": bool(result.available),
            "model": model.model_name if model else None,
            "version": result.model_version or (model.version if model else None),
            "last_activity": activity.get(module_type),
            "detail": (
                "The inference service reports itself available."
                if result.available
                else "No validated production inference service is available."
            ),
        }
    return statuses


def _shared_context(active_section: str, page_title: str) -> dict:
    return {
        "active_section": active_section,
        "page_title": page_title,
        "environment_label": _environment_label(),
        "current_admin": _current_admin(),
        "module_statuses": _module_statuses(),
    }


def _render(template_name: str, *, active_section: str, page_title: str, **context):
    shared = _shared_context(active_section, page_title)
    shared.update(context)
    return render_template(template_name, **shared)


def _detection_filters() -> dict[str, str]:
    return {
        "q": request.args.get("q", "").strip(),
        "date_from": request.args.get("date_from", "").strip(),
        "date_to": request.args.get("date_to", "").strip(),
        "risk": request.args.get("risk", "").strip(),
        "media": request.args.get("media", "").strip(),
        "status": request.args.get("status", "").strip(),
        "classification": request.args.get("classification", "").strip(),
    }


def _filtered_detection_query(
    *, fixed_media_type: str | None = None, module_types: tuple[str, ...] | None = None
):
    filters = _detection_filters()
    query = CommercialDetection.query
    if fixed_media_type:
        query = query.filter(CommercialDetection.media_type == fixed_media_type)
    elif filters["media"]:
        query = query.filter(func.lower(CommercialDetection.media_type) == filters["media"].lower())
    if module_types:
        query = query.filter(
            CommercialDetection.id.in_(
                select(ModuleAnalysis.detection_id).where(ModuleAnalysis.module_type.in_(module_types))
            )
        )
    if filters["status"]:
        query = query.filter(func.lower(CommercialDetection.status) == filters["status"].lower())
    if filters["risk"]:
        query = query.filter(
            CommercialDetection.id.in_(
                select(RiskAssessment.detection_id).where(
                    func.lower(RiskAssessment.level) == filters["risk"].lower()
                )
            )
        )
    if filters["classification"]:
        query = query.filter(
            CommercialDetection.id.in_(
                select(ModuleAnalysis.detection_id).where(
                    func.lower(ModuleAnalysis.outcome) == filters["classification"].lower()
                )
            )
        )
    if filters["q"]:
        pattern = f"%{filters['q']}%"
        matching_modules = select(ModuleAnalysis.detection_id).where(
            or_(ModuleAnalysis.outcome.ilike(pattern), ModuleAnalysis.model_version.ilike(pattern))
        )
        matching_orgs = select(Organization.id).where(
            or_(Organization.name.ilike(pattern), Organization.slug.ilike(pattern))
        )
        query = query.filter(
            or_(
                CommercialDetection.scan_id.ilike(pattern),
                CommercialDetection.media_type.ilike(pattern),
                CommercialDetection.status.ilike(pattern),
                CommercialDetection.id.in_(matching_modules),
                CommercialDetection.organization_id.in_(matching_orgs),
            )
        )
    query = _apply_date_range(
        query, CommercialDetection.created_at, filters["date_from"], filters["date_to"]
    )
    return query.order_by(CommercialDetection.created_at.desc(), CommercialDetection.id.desc()), filters


def _detection_rows(scans: list[CommercialDetection]) -> list[dict]:
    if not scans:
        return []
    detection_ids = [scan.id for scan in scans]
    organization_ids = {scan.organization_id for scan in scans}
    analyses_by_detection: dict[int, list[ModuleAnalysis]] = defaultdict(list)
    analyses = ModuleAnalysis.query.filter(ModuleAnalysis.detection_id.in_(detection_ids)).order_by(
        ModuleAnalysis.id.asc()
    ).all()
    for analysis in analyses:
        analyses_by_detection[analysis.detection_id].append(analysis)
    risks = {
        item.detection_id: item
        for item in RiskAssessment.query.filter(RiskAssessment.detection_id.in_(detection_ids)).all()
    }
    organizations = {
        item.id: item
        for item in Organization.query.filter(Organization.id.in_(organization_ids)).all()
    }
    rows = []
    for scan in scans:
        scan_analyses = analyses_by_detection.get(scan.id, [])
        primary = next(
            (item for item in scan_analyses if item.module_type == scan.media_type),
            scan_analyses[0] if scan_analyses else None,
        )
        risk = risks.get(scan.id)
        organization = organizations.get(scan.organization_id)
        rows.append(
            {
                "id": scan.id,
                "scan_id": scan.scan_id,
                "created_at": scan.created_at,
                "media_type": scan.media_type,
                "status": scan.status,
                "classification": primary.outcome if primary else None,
                "confidence": primary.confidence if primary else None,
                "model_version": primary.model_version if primary else None,
                "risk_level": risk.level if risk else None,
                "risk_status": risk.status if risk else None,
                "risk_score": risk.score if risk else None,
                "organization_id": scan.organization_id,
                "organization_name": organization.name if organization else None,
                "analyst": None,
            }
        )
    return rows


def _paginated_detection_context(
    *, default_per_page: int = DEFAULT_PAGE_SIZE, fixed_media_type: str | None = None,
    module_types: tuple[str, ...] | None = None
) -> dict:
    query, filters = _filtered_detection_query(
        fixed_media_type=fixed_media_type, module_types=module_types
    )
    page, per_page = _pagination_args(default_per_page)
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    return {
        "detection_page": pagination,
        "detection_rows": _detection_rows(pagination.items),
        "detection_filters": filters,
    }


def _risk_distribution() -> dict[str, int]:
    distribution = {
        "CRITICAL": 0,
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
        "REVIEW_REQUIRED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }
    rows = db.session.query(
        RiskAssessment.level, RiskAssessment.status, func.count(RiskAssessment.id)
    ).group_by(RiskAssessment.level, RiskAssessment.status).all()
    for level, status, count in rows:
        key = level or status or "INSUFFICIENT_EVIDENCE"
        distribution[key] = distribution.get(key, 0) + count
    return distribution


def _threat_activity(days: int = 14) -> list[dict]:
    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=days - 1)
    rows = (
        db.session.query(func.date(CommercialDetection.created_at), func.count(CommercialDetection.id))
        .filter(CommercialDetection.created_at >= datetime.combine(start, time.min))
        .group_by(func.date(CommercialDetection.created_at))
        .all()
    )
    counts = {str(day): count for day, count in rows}
    return [
        {
            "date": (start + timedelta(days=offset)).isoformat(),
            "count": counts.get((start + timedelta(days=offset)).isoformat(), 0),
        }
        for offset in range(days)
    ]


def _audit_result(event_type: str) -> str:
    normalized = event_type.upper()
    if any(marker in normalized for marker in FAILURE_EVENT_MARKERS):
        return "FAILURE"
    if any(marker in normalized for marker in SUCCESS_EVENT_MARKERS):
        return "SUCCESS"
    return "RECORDED"


def _audit_result_predicate(result: str):
    event_type = func.upper(CommercialAuditLog.event_type)
    failure = or_(*(event_type.like(f"%{marker}%") for marker in FAILURE_EVENT_MARKERS))
    success = or_(*(event_type.like(f"%{marker}%") for marker in SUCCESS_EVENT_MARKERS))
    if result == "FAILURE":
        return failure
    if result == "SUCCESS":
        return success
    if result == "RECORDED":
        return and_(not_(failure), not_(success))
    return None


def _health_services(module_statuses: dict[str, dict] | None = None) -> list[dict]:
    modules = module_statuses or _module_statuses()
    database_ok = _database_available()
    api_rules = [rule for rule in current_app.url_map.iter_rules() if rule.endpoint.startswith("api_v1.")]
    temp_root = Path(current_app.config["COMMERCIAL_TEMP_FOLDER"])
    storage_ok = temp_root.exists() and temp_root.is_dir()
    risk_result = RuleBasedRiskEngine().evaluate({})
    risk_ok = risk_result.strategy_version == current_app.config["RISK_STRATEGY_VERSION"]
    return [
        {"key": "web", "label": "Web Application", "status": "OPERATIONAL", "detail": "The request completed through the Flask application."},
        {"key": "database", "label": "Database", "status": "OPERATIONAL" if database_ok else "UNAVAILABLE", "detail": "Connectivity check succeeded." if database_ok else "Connectivity check failed."},
        {"key": "api", "label": "Commercial API", "status": "OPERATIONAL" if api_rules else "NOT CONFIGURED", "detail": f"{len(api_rules)} API routes are registered." if api_rules else "No commercial API routes are registered."},
        {"key": "storage", "label": "Temporary Media Storage", "status": "OPERATIONAL" if storage_ok else "NOT CONFIGURED", "detail": "The configured temporary-media directory is present." if storage_ok else "The configured temporary-media directory is absent."},
        {"key": "audio", "label": "Audio Engine", "status": modules["audio"]["status"], "detail": modules["audio"]["detail"]},
        {"key": "video", "label": "Video Engine", "status": modules["video"]["status"], "detail": modules["video"]["detail"]},
        {"key": "face_verification", "label": "Face Engine", "status": modules["face_verification"]["status"], "detail": modules["face_verification"]["detail"]},
        {"key": "liveness", "label": "Liveness Engine", "status": modules["liveness"]["status"], "detail": modules["liveness"]["detail"]},
        {"key": "risk", "label": "Risk Engine", "status": "OPERATIONAL" if risk_ok else "DEGRADED", "detail": f"Strategy {risk_result.strategy_version} is configured."},
    ]


@commercial_bp.get("/")
def security_center():
    """Safe public landing; operational data begins at the protected overview."""

    return render_template(
        "commercial/security_center.html",
        audio_model_available=Path(current_app.config["MODEL_PATH"]).is_file(),
        risk_strategy_version=current_app.config["RISK_STRATEGY_VERSION"],
    )


@commercial_bp.get("/overview")
@login_required
def overview():
    metrics = {
        "critical_events": RiskAssessment.query.filter(
            func.upper(RiskAssessment.level) == "CRITICAL"
        ).count(),
        "review_required": RiskAssessment.query.filter(
            or_(
                func.upper(RiskAssessment.level) == "REVIEW_REQUIRED",
                func.upper(RiskAssessment.status) == "INSUFFICIENT_EVIDENCE",
            )
        ).count(),
        "completed_scans": CommercialDetection.query.filter(
            func.upper(CommercialDetection.status) == "COMPLETED"
        ).count(),
        "detection_volume": CommercialDetection.query.count(),
    }
    recent = CommercialDetection.query.order_by(
        CommercialDetection.created_at.desc(), CommercialDetection.id.desc()
    ).limit(8).all()
    organizations = Organization.query.order_by(Organization.name.asc()).all()
    modules = _module_statuses()
    return _render(
        "commercial/overview.html",
        active_section="overview",
        page_title="Security Overview",
        overview_metrics=metrics,
        threat_activity=_threat_activity(),
        risk_distribution=_risk_distribution(),
        recent_detections=_detection_rows(recent),
        organizations=organizations,
        organization_scope=organizations[0] if len(organizations) == 1 else None,
        health_services=_health_services(modules),
        module_statuses=modules,
        last_updated=datetime.now(timezone.utc),
    )


@commercial_bp.get("/audio")
@login_required
def audio_security():
    audio_status = _module_statuses()["audio"]
    return _render(
        "commercial/audio.html",
        active_section="audio",
        page_title="Audio Security",
        audio_status=audio_status,
        analysis_available=audio_status["available"],
        accepted_extensions=sorted(current_app.config["ALLOWED_AUDIO_EXTENSIONS"]),
        maximum_upload_bytes=current_app.config["AUDIO_MAX_CONTENT_LENGTH"],
        api_endpoint="/api/v1/audio/detect",
        pipeline_stages=(
            "Audio Intake",
            "Validation",
            "Preprocessing",
            "Feature Extraction",
            "Model Inference",
            "Risk Assessment",
        ),
        **_paginated_detection_context(default_per_page=8, fixed_media_type="audio"),
    )


@commercial_bp.get("/video")
@login_required
def video_security():
    service_state = VideoDetectionService().analyze()
    return _render(
        "commercial/video.html",
        active_section="video",
        page_title="Video Security",
        service_state=service_state.to_dict(),
        analysis_available=service_state.available,
        accepted_extensions=sorted(current_app.config["ALLOWED_VIDEO_EXTENSIONS"]),
        maximum_upload_bytes=current_app.config["VIDEO_MAX_CONTENT_LENGTH"],
        maximum_duration_seconds=current_app.config["VIDEO_MAX_DURATION_SECONDS"],
        api_endpoint="/api/v1/video/detect",
        **_paginated_detection_context(default_per_page=8, fixed_media_type="video"),
    )


@commercial_bp.get("/identity")
@login_required
def identity_security():
    face_state = FaceVerificationService().verify()
    liveness_state = LivenessService().check()
    return _render(
        "commercial/identity.html",
        active_section="identity",
        page_title="Identity Security",
        face_verification=face_state.to_dict(),
        liveness=liveness_state.to_dict(),
        identification_supported=False,
        **_paginated_detection_context(
            default_per_page=8, module_types=("face_verification", "liveness")
        ),
    )


@commercial_bp.get("/risk")
@login_required
def risk_intelligence():
    filters = {
        "q": request.args.get("q", "").strip(),
        "level": request.args.get("level", "").strip(),
        "status": request.args.get("status", "").strip(),
        "media": request.args.get("media", "").strip(),
        "date_from": request.args.get("date_from", "").strip(),
        "date_to": request.args.get("date_to", "").strip(),
    }
    query = RiskAssessment.query.join(
        CommercialDetection, CommercialDetection.id == RiskAssessment.detection_id
    )
    if filters["q"]:
        query = query.filter(CommercialDetection.scan_id.ilike(f"%{filters['q']}%"))
    if filters["level"]:
        query = query.filter(func.lower(RiskAssessment.level) == filters["level"].lower())
    if filters["status"]:
        query = query.filter(func.lower(RiskAssessment.status) == filters["status"].lower())
    if filters["media"]:
        query = query.filter(func.lower(CommercialDetection.media_type) == filters["media"].lower())
    query = _apply_date_range(
        query, CommercialDetection.created_at, filters["date_from"], filters["date_to"]
    ).order_by(CommercialDetection.created_at.desc(), RiskAssessment.id.desc())
    page, per_page = _pagination_args()
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    detection_ids = [item.detection_id for item in pagination.items]
    scans = {
        item.id: item
        for item in CommercialDetection.query.filter(CommercialDetection.id.in_(detection_ids)).all()
    } if detection_ids else {}
    rows = [
        {
            "assessment": assessment,
            "detection": scans.get(assessment.detection_id),
            "scan_id": scans[assessment.detection_id].scan_id if assessment.detection_id in scans else None,
            "media_type": scans[assessment.detection_id].media_type if assessment.detection_id in scans else None,
            "created_at": scans[assessment.detection_id].created_at if assessment.detection_id in scans else None,
        }
        for assessment in pagination.items
    ]
    return _render(
        "commercial/risk.html",
        active_section="risk",
        page_title="Risk Intelligence",
        risk_strategy_version=current_app.config["RISK_STRATEGY_VERSION"],
        risk_distribution=_risk_distribution(),
        risk_page=pagination,
        risk_rows=rows,
        risk_filters=filters,
    )


@commercial_bp.get("/detections")
@login_required
def detections():
    return _render(
        "commercial/detections.html",
        active_section="detections",
        page_title="Detection History",
        **_paginated_detection_context(),
    )


@commercial_bp.get("/detections/<scan_id>")
@login_required
def detection_detail(scan_id: str):
    detection = CommercialDetection.query.filter_by(scan_id=scan_id).first_or_404()
    analyses = ModuleAnalysis.query.filter_by(detection_id=detection.id).order_by(
        ModuleAnalysis.id.asc()
    ).all()
    assessment = RiskAssessment.query.filter_by(detection_id=detection.id).first()
    organization = db.session.get(Organization, detection.organization_id)
    audit_events = CommercialAuditLog.query.filter_by(
        resource_type="detection", resource_id=detection.scan_id
    ).order_by(CommercialAuditLog.created_at.asc(), CommercialAuditLog.id.asc()).all()
    model_references = [
        and_(
            func.lower(ModelVersion.model_type) == analysis.module_type.lower(),
            ModelVersion.version == analysis.model_version,
        )
        for analysis in analyses
        if analysis.model_version
    ]
    registered_model_records = (
        ModelVersion.query.filter(or_(*model_references)).order_by(
            ModelVersion.created_at.desc()
        ).all()
        if model_references
        else []
    )
    registered_models = [
        {
            "id": model.id,
            "model_name": model.model_name,
            "model_type": model.model_type,
            "version": model.version,
            "status": model.status,
        }
        for model in registered_model_records
    ]
    timeline = [
        {
            "timestamp": detection.created_at,
            "event_type": "DETECTION_CREATED",
            "actor_type": "system",
            "actor_id": None,
        }
    ]
    timeline.extend(
        {
            "timestamp": event.created_at,
            "event_type": event.event_type,
            "actor_type": event.actor_type,
            "actor_id": event.actor_id,
        }
        for event in audit_events
    )
    timeline.sort(key=lambda item: (item["timestamp"] or datetime.min, item["event_type"]))
    return _render(
        "commercial/detection_detail.html",
        active_section="detections",
        page_title=f"Detection {detection.scan_id}",
        detection=detection,
        organization=organization,
        module_analyses=analyses,
        risk_assessment=assessment,
        registered_models=registered_models,
        audit_events=audit_events,
        activity_timeline=timeline,
        assigned_analyst=None,
    )


@commercial_bp.get("/investigations")
@login_required
def investigations():
    return _render(
        "commercial/investigations.html",
        active_section="investigations",
        page_title="Investigations",
        investigations_available=False,
        unavailable_reason="Case-management data and workflows are not implemented.",
    )


@commercial_bp.get("/audit-logs")
@login_required
def audit_logs():
    filters = {
        "event": request.args.get("event", request.args.get("event_type", "")).strip(),
        "actor": request.args.get("actor", "").strip(),
        "organization": request.args.get("organization", "").strip(),
        "resource": request.args.get("resource", "").strip(),
        "result": request.args.get("result", "").strip().upper(),
        "date_from": request.args.get("date_from", "").strip(),
        "date_to": request.args.get("date_to", "").strip(),
    }
    query = CommercialAuditLog.query
    if filters["event"]:
        query = query.filter(CommercialAuditLog.event_type.ilike(f"%{filters['event']}%"))
    if filters["actor"]:
        pattern = f"%{filters['actor']}%"
        query = query.filter(
            or_(CommercialAuditLog.actor_type.ilike(pattern), CommercialAuditLog.actor_id.ilike(pattern))
        )
    if filters["organization"]:
        query = query.filter(
            CommercialAuditLog.organization_id.in_(
                select(Organization.id).where(
                    or_(
                        Organization.name.ilike(f"%{filters['organization']}%"),
                        Organization.slug.ilike(f"%{filters['organization']}%"),
                    )
                )
            )
        )
    if filters["resource"]:
        pattern = f"%{filters['resource']}%"
        query = query.filter(
            or_(CommercialAuditLog.resource_type.ilike(pattern), CommercialAuditLog.resource_id.ilike(pattern))
        )
    result_predicate = _audit_result_predicate(filters["result"])
    if result_predicate is not None:
        query = query.filter(result_predicate)
    query = _apply_date_range(
        query, CommercialAuditLog.created_at, filters["date_from"], filters["date_to"]
    ).order_by(CommercialAuditLog.created_at.desc(), CommercialAuditLog.id.desc())
    page, per_page = _pagination_args()
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    organization_ids = {event.organization_id for event in pagination.items}
    organizations = {
        organization.id: organization
        for organization in Organization.query.filter(Organization.id.in_(organization_ids)).all()
    } if organization_ids else {}
    rows = [
        {
            "id": event.id,
            "created_at": event.created_at,
            "actor_type": event.actor_type,
            "actor_id": event.actor_id,
            "event_type": event.event_type,
            "resource_type": event.resource_type,
            "resource_id": event.resource_id,
            "organization_id": event.organization_id,
            "organization_name": organizations[event.organization_id].name if event.organization_id in organizations else None,
            "ip_address": event.ip_address,
            "result": _audit_result(event.event_type),
        }
        for event in pagination.items
    ]
    return _render(
        "commercial/audit_logs.html",
        active_section="audit_logs",
        page_title="Audit Logs",
        audit_page=pagination,
        audit_rows=rows,
        audit_filters=filters,
        audit_result_is_derived=True,
    )


@commercial_bp.get("/api-management")
@login_required
def api_management():
    filters = {
        "q": request.args.get("q", "").strip(),
        "organization": request.args.get("organization", "").strip(),
        "status": request.args.get("status", "").strip(),
    }
    query = ApiCredential.query
    if filters["q"]:
        pattern = f"%{filters['q']}%"
        query = query.filter(or_(ApiCredential.name.ilike(pattern), ApiCredential.key_prefix.ilike(pattern)))
    if filters["organization"]:
        query = query.filter(
            ApiCredential.organization_id.in_(
                select(Organization.id).where(
                    or_(
                        Organization.name.ilike(f"%{filters['organization']}%"),
                        Organization.slug.ilike(f"%{filters['organization']}%"),
                    )
                )
            )
        )
    if filters["status"].lower() in {"active", "inactive"}:
        query = query.filter(ApiCredential.is_active.is_(filters["status"].lower() == "active"))
    query = query.order_by(ApiCredential.created_at.desc(), ApiCredential.id.desc())
    page, per_page = _pagination_args()
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    organization_ids = {credential.organization_id for credential in pagination.items}
    organizations = {
        organization.id: organization
        for organization in Organization.query.filter(Organization.id.in_(organization_ids)).all()
    } if organization_ids else {}
    credentials = [
        {
            "id": credential.id,
            "organization_id": credential.organization_id,
            "organization_name": organizations[credential.organization_id].name if credential.organization_id in organizations else None,
            "name": credential.name,
            "masked_key": f"{credential.key_prefix}…",
            "is_active": credential.is_active,
            "created_at": credential.created_at,
            "last_used_at": credential.last_used_at,
        }
        for credential in pagination.items
    ]
    endpoints = []
    for rule in current_app.url_map.iter_rules():
        if not rule.endpoint.startswith("api_v1."):
            continue
        for method in sorted(rule.methods - {"HEAD", "OPTIONS"}):
            endpoints.append({"method": method, "path": rule.rule, "endpoint": rule.endpoint})
    endpoints.sort(key=lambda item: (item["path"], item["method"]))
    return _render(
        "commercial/api_management.html",
        active_section="api_management",
        page_title="API Management",
        api_routes_registered=bool(endpoints) and _database_available(),
        api_base_path="/api/v1/",
        authentication_header=current_app.config["API_KEY_HEADER"],
        endpoints=endpoints,
        credential_page=_pagination_metadata(pagination),
        credentials=credentials,
        credential_filters=filters,
        usage={
            "detections": CommercialDetection.query.count(),
            "audit_events": CommercialAuditLog.query.count(),
            "active_credentials": ApiCredential.query.filter_by(is_active=True).count(),
        },
    )


@commercial_bp.get("/models")
@login_required
def models():
    filters = {
        "q": request.args.get("q", "").strip(),
        "type": request.args.get("type", request.args.get("model_type", "")).strip(),
        "status": request.args.get("status", "").strip(),
    }
    query = ModelVersion.query
    if filters["q"]:
        pattern = f"%{filters['q']}%"
        query = query.filter(
            or_(
                ModelVersion.model_id.ilike(pattern),
                ModelVersion.model_name.ilike(pattern),
                ModelVersion.task.ilike(pattern),
                ModelVersion.version.ilike(pattern),
            )
        )
    if filters["type"]:
        query = query.filter(func.lower(ModelVersion.model_type) == filters["type"].lower())
    if filters["status"]:
        query = query.filter(func.lower(ModelVersion.status) == filters["status"].lower())
    query = query.order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc())
    page, per_page = _pagination_args()
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    model_path = Path(current_app.config["MODEL_PATH"])
    model_rows = [
        {
            "id": model.id,
            "model_id": model.model_id,
            "model_name": model.model_name,
            "model_type": model.model_type,
            "version": model.version,
            "task": model.task,
            "status": model.status,
            "validation_recorded": bool(model.validation_metrics),
            "preprocessing_version": model.preprocessing_version,
            "deployed_at": model.deployed_at,
        }
        for model in pagination.items
    ]
    return _render(
        "commercial/models.html",
        active_section="models",
        page_title="Model Registry",
        model_page=_pagination_metadata(pagination),
        model_rows=model_rows,
        model_filters=filters,
        configured_audio_artifact_present=model_path.is_file(),
        configured_audio_artifact_name=model_path.name,
    )


@commercial_bp.get("/models/<int:model_version_id>")
@login_required
def model_detail(model_version_id: int):
    record = ModelVersion.query.filter_by(id=model_version_id).first_or_404()
    artifact_reference, artifact_reference_redacted = _safe_artifact_reference(
        record.artifact_reference
    )
    validation_metrics = _safe_validation_value(record.validation_metrics)
    model_version = {
        "id": record.id,
        "model_id": record.model_id,
        "model_name": record.model_name,
        "model_type": record.model_type,
        "version": record.version,
        "task": record.task,
        "status": record.status,
        "artifact_reference": artifact_reference,
        "validation_metrics": validation_metrics,
        "preprocessing_version": record.preprocessing_version,
        "created_at": record.created_at,
        "deployed_at": record.deployed_at,
    }
    is_deployed = record.status.upper() in DEPLOYED_MODEL_STATUSES
    configured_for_runtime = (
        record.model_type.lower() == "audio"
        and is_deployed
        and Path(current_app.config["MODEL_PATH"]).is_file()
    )
    return _render(
        "commercial/model_detail.html",
        active_section="models",
        page_title=f"{record.model_name} {record.version}",
        model_version=model_version,
        deployment_facts={
            "status": record.status,
            "is_deployed": is_deployed,
            "deployed_at": record.deployed_at,
            "configured_for_runtime": configured_for_runtime,
        },
        validation_facts={
            "available": bool(validation_metrics),
            "metrics": validation_metrics,
        },
        preprocessing_facts={
            "version": record.preprocessing_version,
            "recorded": bool(record.preprocessing_version),
        },
        artifact_reference_redacted=artifact_reference_redacted,
        artifact_was_loaded=False,
    )


@commercial_bp.get("/system-health")
@login_required
def system_health():
    modules = _module_statuses()
    services = _health_services(modules)
    required_keys = {"web", "database", "api", "storage", "risk"}
    return _render(
        "commercial/system_health.html",
        active_section="system_health",
        page_title="System Health",
        health_services=services,
        all_required_services_operational=all(
            service["status"] == "OPERATIONAL"
            for service in services
            if service["key"] in required_keys
        ),
        checked_at=datetime.now(timezone.utc),
        module_statuses=modules,
    )


@commercial_bp.get("/organizations")
@login_required
def organizations():
    filters = {
        "q": request.args.get("q", "").strip(),
        "status": request.args.get("status", "").strip(),
    }
    query = Organization.query
    if filters["q"]:
        pattern = f"%{filters['q']}%"
        query = query.filter(or_(Organization.name.ilike(pattern), Organization.slug.ilike(pattern)))
    if filters["status"].lower() in {"active", "inactive"}:
        query = query.filter(Organization.is_active.is_(filters["status"].lower() == "active"))
    query = query.order_by(Organization.name.asc(), Organization.id.asc())
    page, per_page = _pagination_args()
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    organization_ids = [organization.id for organization in pagination.items]
    detection_counts = dict(
        db.session.query(CommercialDetection.organization_id, func.count(CommercialDetection.id))
        .filter(CommercialDetection.organization_id.in_(organization_ids))
        .group_by(CommercialDetection.organization_id)
        .all()
    ) if organization_ids else {}
    credential_counts = dict(
        db.session.query(ApiCredential.organization_id, func.count(ApiCredential.id))
        .filter(ApiCredential.organization_id.in_(organization_ids), ApiCredential.is_active.is_(True))
        .group_by(ApiCredential.organization_id)
        .all()
    ) if organization_ids else {}
    user_counts = dict(
        db.session.query(OrganizationUser.organization_id, func.count(OrganizationUser.id))
        .filter(OrganizationUser.organization_id.in_(organization_ids))
        .group_by(OrganizationUser.organization_id)
        .all()
    ) if organization_ids else {}
    latest_activity = dict(
        db.session.query(CommercialDetection.organization_id, func.max(CommercialDetection.created_at))
        .filter(CommercialDetection.organization_id.in_(organization_ids))
        .group_by(CommercialDetection.organization_id)
        .all()
    ) if organization_ids else {}
    rows = [
        {
            "id": organization.id,
            "name": organization.name,
            "slug": organization.slug,
            "is_active": organization.is_active,
            "created_at": organization.created_at,
            "detection_count": detection_counts.get(organization.id, 0),
            "active_credential_count": credential_counts.get(organization.id, 0),
            "user_count": user_counts.get(organization.id, 0),
            "last_activity": latest_activity.get(organization.id),
        }
        for organization in pagination.items
    ]
    return _render(
        "commercial/organizations.html",
        active_section="organizations",
        page_title="Organizations",
        organization_page=pagination,
        organization_rows=rows,
        organization_filters=filters,
    )


@commercial_bp.get("/organizations/<int:organization_id>")
@login_required
def organization_detail(organization_id: int):
    organization = Organization.query.filter_by(id=organization_id).first_or_404()
    users = OrganizationUser.query.filter_by(organization_id=organization.id).order_by(
        OrganizationUser.email.asc(), OrganizationUser.id.asc()
    ).all()
    credentials = ApiCredential.query.filter_by(organization_id=organization.id).order_by(
        ApiCredential.created_at.desc(), ApiCredential.id.desc()
    ).all()
    detection_query = CommercialDetection.query.filter_by(organization_id=organization.id)
    recent_detections = detection_query.order_by(
        CommercialDetection.created_at.desc(), CommercialDetection.id.desc()
    ).limit(10).all()
    media_distribution = dict(
        db.session.query(CommercialDetection.media_type, func.count(CommercialDetection.id))
        .filter(CommercialDetection.organization_id == organization.id)
        .group_by(CommercialDetection.media_type)
        .all()
    )
    status_distribution = dict(
        db.session.query(CommercialDetection.status, func.count(CommercialDetection.id))
        .filter(CommercialDetection.organization_id == organization.id)
        .group_by(CommercialDetection.status)
        .all()
    )
    risk_distribution = dict(
        db.session.query(RiskAssessment.level, func.count(RiskAssessment.id))
        .join(CommercialDetection, CommercialDetection.id == RiskAssessment.detection_id)
        .filter(CommercialDetection.organization_id == organization.id)
        .group_by(RiskAssessment.level)
        .all()
    )
    latest_activity = db.session.query(func.max(CommercialDetection.created_at)).filter(
        CommercialDetection.organization_id == organization.id
    ).scalar()
    return _render(
        "commercial/organization_detail.html",
        active_section="organizations",
        page_title=organization.name,
        organization=organization,
        organization_users=[
            {
                "id": user.id,
                "email": user.email,
                "role": user.role,
                "is_active": user.is_active,
            }
            for user in users
        ],
        credential_summaries=[
            {
                "id": credential.id,
                "name": credential.name,
                "masked_key": f"{credential.key_prefix}…",
                "is_active": credential.is_active,
                "created_at": credential.created_at,
                "last_used_at": credential.last_used_at,
            }
            for credential in credentials
        ],
        detection_summary={
            "total": detection_query.count(),
            "latest_activity": latest_activity,
            "by_media_type": media_distribution,
            "by_status": status_distribution,
            "by_risk": {
                (level or "INSUFFICIENT_EVIDENCE"): count
                for level, count in risk_distribution.items()
            },
        },
        recent_detections=_detection_rows(recent_detections),
        user_count=len(users),
        credential_count=len(credentials),
    )


@commercial_bp.get("/users")
@login_required
def users():
    filters = {
        "q": request.args.get("q", "").strip(),
        "role": request.args.get("role", "").strip(),
        "status": request.args.get("status", "").strip(),
        "organization": request.args.get("organization", "").strip(),
    }
    query = OrganizationUser.query
    if filters["q"]:
        query = query.filter(OrganizationUser.email.ilike(f"%{filters['q']}%"))
    if filters["role"]:
        query = query.filter(func.lower(OrganizationUser.role) == filters["role"].lower())
    if filters["status"].lower() in {"active", "inactive"}:
        query = query.filter(OrganizationUser.is_active.is_(filters["status"].lower() == "active"))
    if filters["organization"]:
        query = query.filter(
            OrganizationUser.organization_id.in_(
                select(Organization.id).where(
                    or_(
                        Organization.name.ilike(f"%{filters['organization']}%"),
                        Organization.slug.ilike(f"%{filters['organization']}%"),
                    )
                )
            )
        )
    query = query.order_by(OrganizationUser.email.asc(), OrganizationUser.id.asc())
    page, per_page = _pagination_args()
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    organization_ids = {user.organization_id for user in pagination.items}
    organization_map = {
        organization.id: organization
        for organization in Organization.query.filter(Organization.id.in_(organization_ids)).all()
    } if organization_ids else {}
    rows = [
        {
            "id": user.id,
            "email": user.email,
            "role": user.role,
            "is_active": user.is_active,
            "organization_id": user.organization_id,
            "organization_name": organization_map[user.organization_id].name if user.organization_id in organization_map else None,
        }
        for user in pagination.items
    ]
    return _render(
        "commercial/users.html",
        active_section="users",
        page_title="Users and Roles",
        user_page=pagination,
        user_rows=rows,
        user_filters=filters,
        rbac_controls_available=False,
        rbac_unavailable_reason="Commercial role administration and authorization enforcement are not implemented.",
    )


@commercial_bp.get("/settings")
@login_required
def settings():
    return _render(
        "commercial/settings.html",
        active_section="settings",
        page_title="Settings",
        safe_settings={
            "environment": _environment_label(),
            "api_base_path": "/api/v1/",
            "api_key_header": current_app.config["API_KEY_HEADER"],
            "risk_strategy_version": current_app.config["RISK_STRATEGY_VERSION"],
            "audio_max_upload_bytes": current_app.config["AUDIO_MAX_CONTENT_LENGTH"],
            "video_max_upload_bytes": current_app.config["VIDEO_MAX_CONTENT_LENGTH"],
            "video_max_duration_seconds": current_app.config["VIDEO_MAX_DURATION_SECONDS"],
            "allowed_audio_extensions": sorted(current_app.config["ALLOWED_AUDIO_EXTENSIONS"]),
            "allowed_video_extensions": sorted(current_app.config["ALLOWED_VIDEO_EXTENSIONS"]),
        },
        settings_controls_available=False,
        settings_unavailable_reason="Persistent commercial settings and policy controls are not implemented.",
    )
