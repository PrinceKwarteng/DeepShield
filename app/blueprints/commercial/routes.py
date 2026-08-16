"""Administrator-facing commercial security-center views backed by real state."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
import hashlib
from pathlib import Path
import secrets
from threading import Lock

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    g,
    make_response,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sqlalchemy import and_, func, not_, or_, select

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
from app.security.csrf import csrf_protected
from app.security.passwords import (
    normalize_email,
    password_hash_matches,
    password_policy_errors,
    valid_email,
)
from app.security.rbac import (
    ORGANIZATION_ROLES,
    PLATFORM_CONTEXT_KEY,
    canonical_role,
    commercial_login_required,
    current_principal,
    permission_required,
    platform_admin_required,
    record_commercial_event,
    require_tenant_access,
    safe_next_url,
    tenant_scope,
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
DEFAULT_LOGIN_MAX_ATTEMPTS = 5
DEFAULT_LOGIN_WINDOW_SECONDS = 300
DEFAULT_LOGIN_LOCK_SECONDS = 300
DEFAULT_LOGIN_BUCKET_LIMIT = 2048
LOGIN_READY_SETUP_STATUSES = {"active", "complete", "completed", "setup_required"}
# This bounded process-local limiter survives cookie clearing but does not coordinate
# across multiple worker processes; production deployments still need an external limiter.
_LOGIN_THROTTLE_BUCKETS: dict[str, dict[str, float | int]] = {}
_LOGIN_THROTTLE_LOCK = Lock()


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
    """Compatibility context for templates that predate commercial principals."""

    principal = current_principal()
    if principal is None:
        return None
    return {
        "id": principal.id,
        "username": principal.display_name,
        "email": principal.email,
        "role": principal.role,
    }


def _visible_organizations(principal=None) -> list[Organization]:
    identity = principal or current_principal()
    if identity is None:
        return []
    query = Organization.query.filter(Organization.is_active.is_(True)).order_by(
        Organization.name.asc(), Organization.id.asc()
    )
    if not identity.is_platform_admin:
        return query.filter(Organization.id == identity.organization_id).all()
    if identity.tenant_id is not None:
        return query.filter(Organization.id == identity.tenant_id).all()
    return query.all()


def _organization_options(principal=None) -> list[dict]:
    identity = principal or current_principal()
    if identity is None:
        return []
    query = Organization.query.filter(Organization.is_active.is_(True))
    if not identity.is_platform_admin:
        query = query.filter(Organization.id == identity.organization_id)
    return [
        {
            "id": organization.id,
            "name": organization.name,
            "slug": organization.slug,
            "is_active": organization.is_active,
        }
        for organization in query.order_by(Organization.name.asc(), Organization.id.asc()).all()
    ]


def _active_mutation_organization(principal=None) -> Organization:
    """Resolve mutation tenancy from the authenticated principal, never form data."""

    identity = principal or current_principal()
    if identity is None:
        abort(401)
    organization_id = identity.tenant_id
    if organization_id is None:
        abort(400, description="Select an active organization before making this change.")
    organization = db.session.get(Organization, organization_id)
    if organization is None or not organization.is_active:
        abort(404)
    require_tenant_access(organization.id, identity)
    return organization


def _no_store_response(body, status: int = 200):
    response = make_response(body, status)
    response.headers["Cache-Control"] = "no-store, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


def _invalidate_principal_cache() -> None:
    """Force identity re-resolution after this request changes session identity state."""

    g.pop("commercial_principal", None)


def _login_limits() -> tuple[int, int, int, int]:
    max_attempts = max(
        int(current_app.config.get("COMMERCIAL_LOGIN_MAX_ATTEMPTS", DEFAULT_LOGIN_MAX_ATTEMPTS)),
        1,
    )
    window_seconds = max(
        int(current_app.config.get("COMMERCIAL_LOGIN_WINDOW_SECONDS", DEFAULT_LOGIN_WINDOW_SECONDS)),
        1,
    )
    lock_seconds = max(
        int(current_app.config.get("COMMERCIAL_LOGIN_LOCK_SECONDS", DEFAULT_LOGIN_LOCK_SECONDS)),
        1,
    )
    bucket_limit = max(
        int(current_app.config.get("COMMERCIAL_LOGIN_BUCKET_LIMIT", DEFAULT_LOGIN_BUCKET_LIMIT)),
        32,
    )
    return max_attempts, window_seconds, lock_seconds, bucket_limit


def _login_throttle_key(organization_slug: str, email: str) -> str:
    source = request.remote_addr or "unknown"
    app_identity = id(current_app._get_current_object())
    material = f"{app_identity}\0{source}\0{organization_slug}\0{email}".encode(
        "utf-8", errors="replace"
    )
    return hashlib.sha256(material).hexdigest()


def _prune_login_buckets(now_timestamp: float, bucket_limit: int, retention: int) -> None:
    stale_keys = [
        key
        for key, bucket in _LOGIN_THROTTLE_BUCKETS.items()
        if now_timestamp - float(bucket.get("last_seen", 0)) > retention
        and float(bucket.get("locked_until", 0)) <= now_timestamp
    ]
    for key in stale_keys:
        _LOGIN_THROTTLE_BUCKETS.pop(key, None)
    overflow = len(_LOGIN_THROTTLE_BUCKETS) - bucket_limit
    if overflow > 0:
        oldest = sorted(
            _LOGIN_THROTTLE_BUCKETS,
            key=lambda item: float(_LOGIN_THROTTLE_BUCKETS[item].get("last_seen", 0)),
        )[:overflow]
        for key in oldest:
            _LOGIN_THROTTLE_BUCKETS.pop(key, None)


def _login_is_throttled(key: str, now_timestamp: float) -> bool:
    _, window_seconds, lock_seconds, bucket_limit = _login_limits()
    with _LOGIN_THROTTLE_LOCK:
        _prune_login_buckets(
            now_timestamp,
            bucket_limit,
            max(window_seconds, lock_seconds) * 2,
        )
        bucket = _LOGIN_THROTTLE_BUCKETS.get(key)
        if bucket is None:
            return False
        bucket["last_seen"] = now_timestamp
        return float(bucket.get("locked_until", 0)) > now_timestamp


def _record_login_failure(key: str, now_timestamp: float) -> None:
    max_attempts, window_seconds, lock_seconds, bucket_limit = _login_limits()
    with _LOGIN_THROTTLE_LOCK:
        _prune_login_buckets(
            now_timestamp,
            bucket_limit,
            max(window_seconds, lock_seconds) * 2,
        )
        bucket = _LOGIN_THROTTLE_BUCKETS.get(key)
        if bucket is None and len(_LOGIN_THROTTLE_BUCKETS) >= bucket_limit:
            oldest_key = min(
                _LOGIN_THROTTLE_BUCKETS,
                key=lambda item: float(_LOGIN_THROTTLE_BUCKETS[item].get("last_seen", 0)),
            )
            _LOGIN_THROTTLE_BUCKETS.pop(oldest_key, None)
        if bucket is None or now_timestamp - float(bucket.get("started", 0)) > window_seconds:
            bucket = {
                "started": now_timestamp,
                "count": 0,
                "locked_until": 0,
                "last_seen": now_timestamp,
            }
            _LOGIN_THROTTLE_BUCKETS[key] = bucket
        bucket["count"] = int(bucket.get("count", 0)) + 1
        bucket["last_seen"] = now_timestamp
        if int(bucket["count"]) >= max_attempts:
            bucket["locked_until"] = now_timestamp + lock_seconds


def _clear_login_throttle(key: str) -> None:
    with _LOGIN_THROTTLE_LOCK:
        _LOGIN_THROTTLE_BUCKETS.pop(key, None)


def _temporary_password() -> str:
    """Generate a policy-compliant one-time password without persisting plaintext."""

    return f"Ds7!{secrets.token_urlsafe(24)}"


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


def _last_module_activity(principal=None) -> dict[str, datetime]:
    query = db.session.query(
        ModuleAnalysis.module_type, func.max(CommercialDetection.created_at)
    ).join(CommercialDetection, CommercialDetection.id == ModuleAnalysis.detection_id)
    query = tenant_scope(query, CommercialDetection.organization_id, principal)
    rows = query.group_by(ModuleAnalysis.module_type).all()
    return dict(rows)


def _module_statuses(principal=None) -> dict[str, dict]:
    """Use service contracts, registry records, and the configured artifact path."""

    latest, deployed = _registered_models()
    activity = _last_module_activity(principal)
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
    principal = current_principal()
    return {
        "active_section": active_section,
        "page_title": page_title,
        "environment_label": _environment_label(),
        "current_principal": principal.to_template_dict() if principal is not None else None,
        "current_admin": _current_admin(),
        "available_organizations": _organization_options(principal),
        "organization_roles": ORGANIZATION_ROLES,
        "module_statuses": _module_statuses(principal),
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
    *,
    fixed_media_type: str | None = None,
    module_types: tuple[str, ...] | None = None,
    principal=None,
):
    filters = _detection_filters()
    query = tenant_scope(CommercialDetection.query, CommercialDetection.organization_id, principal)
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
    module_types: tuple[str, ...] | None = None, principal=None
) -> dict:
    query, filters = _filtered_detection_query(
        fixed_media_type=fixed_media_type, module_types=module_types, principal=principal
    )
    page, per_page = _pagination_args(default_per_page)
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    return {
        "detection_page": pagination,
        "detection_rows": _detection_rows(pagination.items),
        "detection_filters": filters,
    }


def _risk_distribution(principal=None) -> dict[str, int]:
    distribution = {
        "CRITICAL": 0,
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
        "REVIEW_REQUIRED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }
    query = db.session.query(
        RiskAssessment.level, RiskAssessment.status, func.count(RiskAssessment.id)
    ).join(CommercialDetection, CommercialDetection.id == RiskAssessment.detection_id)
    query = tenant_scope(query, CommercialDetection.organization_id, principal)
    rows = query.group_by(RiskAssessment.level, RiskAssessment.status).all()
    for level, status, count in rows:
        key = level or status or "INSUFFICIENT_EVIDENCE"
        distribution[key] = distribution.get(key, 0) + count
    return distribution


def _threat_activity(days: int = 14, principal=None) -> list[dict]:
    today = datetime.now(timezone.utc).date()
    start = today - timedelta(days=days - 1)
    query = db.session.query(
        func.date(CommercialDetection.created_at), func.count(CommercialDetection.id)
    )
    query = tenant_scope(query, CommercialDetection.organization_id, principal)
    rows = (
        query.filter(CommercialDetection.created_at >= datetime.combine(start, time.min))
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


@commercial_bp.route("/login", methods=["GET", "POST"])
@csrf_protected
def login():
    principal = current_principal()
    if principal is not None:
        destination = "commercial.change_password" if principal.setup_required else "commercial.overview"
        return redirect(url_for(destination))

    requested_next = request.values.get("next", "")
    next_url = safe_next_url(requested_next)
    organization_slug = request.form.get(
        "organization_slug", request.form.get("organization", "")
    ).strip().casefold()
    email = normalize_email(request.form.get("email", ""))
    error = None
    status_code = 200

    if request.method == "POST":
        now = datetime.now(timezone.utc)
        throttle_key = _login_throttle_key(organization_slug, email)
        if _login_is_throttled(throttle_key, now.timestamp()):
            record_commercial_event(
                "COMMERCIAL_LOGIN_FAILED",
                actor_type="anonymous",
                resource_type="authentication",
                resource_id="throttled",
            )
            db.session.commit()
            error = "Unable to sign in with those credentials."
            status_code = 429
        else:
            organization = Organization.query.filter(
                func.lower(Organization.slug) == organization_slug
            ).first()
            user = None
            if organization is not None:
                user = OrganizationUser.query.filter(
                    OrganizationUser.organization_id == organization.id,
                    func.lower(OrganizationUser.email) == email,
                ).first()
            password_matches = password_hash_matches(
                user.password_hash if user is not None else None,
                request.form.get("password", ""),
            )
            valid_login = bool(
                organization is not None
                and organization.is_active
                and user is not None
                and user.is_active
                and canonical_role(user.role) in ORGANIZATION_ROLES
                and user.setup_status.strip().casefold() in LOGIN_READY_SETUP_STATUSES
                and password_matches
            )
            if not valid_login:
                _record_login_failure(throttle_key, now.timestamp())
                record_commercial_event(
                    "COMMERCIAL_LOGIN_FAILED",
                    organization_id=organization.id if organization is not None else None,
                    actor_type="anonymous",
                    resource_type="authentication",
                )
                db.session.commit()
                error = "Unable to sign in with those credentials."
                status_code = 401
            else:
                _clear_login_throttle(throttle_key)
                session.clear()
                session["commercial_user_id"] = user.id
                session["commercial_auth_version"] = user.auth_version
                session.permanent = True
                _invalidate_principal_cache()
                user.last_login_at = now
                record_commercial_event(
                    "COMMERCIAL_LOGIN_SUCCESS",
                    organization_id=organization.id,
                    actor_type="organization_user",
                    actor_id=str(user.id),
                    resource_type="authentication",
                    resource_id=str(user.id),
                )
                db.session.commit()
                if user.setup_status.strip().casefold() == "setup_required":
                    return redirect(url_for("commercial.change_password"))
                return redirect(next_url or url_for("commercial.overview"))

    body = render_template(
        "commercial/login.html",
        error=error,
        organization_slug=organization_slug,
        email=email,
        next_url=next_url or "",
        environment_label=_environment_label(),
    )
    return _no_store_response(body, status_code)


@commercial_bp.post("/logout")
@commercial_login_required
@csrf_protected
def logout():
    principal = current_principal()
    try:
        if principal.principal_type == "organization_user":
            identity = db.session.get(OrganizationUser, principal.id)
        else:
            identity = db.session.get(AdminUser, principal.id)
        if identity is not None:
            identity.invalidate_sessions()
        record_commercial_event(
            "COMMERCIAL_LOGOUT",
            principal=principal,
            resource_type="authentication",
            resource_id=str(principal.id),
        )
        db.session.commit()
    finally:
        session.clear()
        _invalidate_principal_cache()
    return redirect(url_for("commercial.login"))


@commercial_bp.route("/change-password", methods=["GET", "POST"])
@commercial_login_required
@csrf_protected
def change_password():
    principal = current_principal()
    if principal is None or principal.principal_type != "organization_user":
        abort(403)
    user = db.session.get(OrganizationUser, principal.id)
    if user is None:
        abort(404)

    errors: list[str] = []
    if request.method == "POST":
        current_password = request.form.get("current_password", "")
        new_password = request.form.get("new_password", request.form.get("password", ""))
        confirmation = request.form.get("confirm_password", "")
        if not user.check_password(current_password):
            errors.append("The current password is incorrect.")
        errors.extend(password_policy_errors(new_password))
        if new_password != confirmation:
            errors.append("The new password and confirmation do not match.")
        if current_password and new_password == current_password:
            errors.append("The new password must differ from the current password.")
        if not errors:
            user.set_password(new_password)
            user.setup_status = "active"
            session["commercial_auth_version"] = user.auth_version
            _invalidate_principal_cache()
            record_commercial_event(
                "COMMERCIAL_PASSWORD_CHANGED",
                organization_id=user.organization_id,
                principal=principal,
                resource_type="organization_user",
                resource_id=str(user.id),
            )
            db.session.commit()
            flash("Password updated.", "success")
            return redirect(url_for("commercial.overview"))

    body = _render(
        "commercial/change_password.html",
        active_section="settings",
        page_title="Change Password",
        errors=errors,
        setup_required=principal.setup_required,
    )
    return _no_store_response(body, 400 if errors else 200)


@commercial_bp.get("/")
def security_center():
    """Safe public landing; operational data begins at the protected overview."""

    return render_template(
        "commercial/security_center.html",
        audio_model_available=Path(current_app.config["MODEL_PATH"]).is_file(),
        risk_strategy_version=current_app.config["RISK_STRATEGY_VERSION"],
    )


@commercial_bp.get("/overview")
@permission_required("detections.view")
def overview():
    principal = current_principal()
    detection_query = tenant_scope(
        CommercialDetection.query, CommercialDetection.organization_id, principal
    )
    risk_query = RiskAssessment.query.join(
        CommercialDetection, CommercialDetection.id == RiskAssessment.detection_id
    )
    risk_query = tenant_scope(risk_query, CommercialDetection.organization_id, principal)
    metrics = {
        "critical_events": risk_query.filter(
            func.upper(RiskAssessment.level) == "CRITICAL"
        ).count(),
        "review_required": risk_query.filter(
            or_(
                func.upper(RiskAssessment.level) == "REVIEW_REQUIRED",
                func.upper(RiskAssessment.status) == "INSUFFICIENT_EVIDENCE",
            )
        ).count(),
        "completed_scans": detection_query.filter(
            func.upper(CommercialDetection.status) == "COMPLETED"
        ).count(),
        "detection_volume": detection_query.count(),
    }
    recent = detection_query.order_by(
        CommercialDetection.created_at.desc(), CommercialDetection.id.desc()
    ).limit(8).all()
    organizations = _visible_organizations(principal)
    modules = _module_statuses(principal)
    return _render(
        "commercial/overview.html",
        active_section="overview",
        page_title="Security Overview",
        overview_metrics=metrics,
        threat_activity=_threat_activity(principal=principal),
        risk_distribution=_risk_distribution(principal),
        recent_detections=_detection_rows(recent),
        organizations=organizations,
        organization_scope=organizations[0] if len(organizations) == 1 else None,
        health_services=_health_services(modules) if principal.can("system_health.view") else [],
        health_services_available=principal.can("system_health.view"),
        module_statuses=modules,
        last_updated=datetime.now(timezone.utc),
    )


@commercial_bp.get("/audio")
@permission_required("detections.view")
def audio_security():
    principal = current_principal()
    audio_status = _module_statuses(principal)["audio"]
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
        **_paginated_detection_context(
            default_per_page=8, fixed_media_type="audio", principal=principal
        ),
    )


@commercial_bp.get("/video")
@permission_required("detections.view")
def video_security():
    principal = current_principal()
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
        **_paginated_detection_context(
            default_per_page=8, fixed_media_type="video", principal=principal
        ),
    )


@commercial_bp.get("/identity")
@permission_required("detections.view")
def identity_security():
    principal = current_principal()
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
            default_per_page=8,
            module_types=("face_verification", "liveness"),
            principal=principal,
        ),
    )


@commercial_bp.get("/risk")
@permission_required("detections.view")
def risk_intelligence():
    principal = current_principal()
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
    query = tenant_scope(query, CommercialDetection.organization_id, principal)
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
        risk_distribution=_risk_distribution(principal),
        risk_page=pagination,
        risk_rows=rows,
        risk_filters=filters,
    )


@commercial_bp.get("/detections")
@permission_required("detections.view")
def detections():
    principal = current_principal()
    return _render(
        "commercial/detections.html",
        active_section="detections",
        page_title="Detection History",
        **_paginated_detection_context(principal=principal),
    )


@commercial_bp.get("/detections/<scan_id>")
@permission_required("detections.view")
def detection_detail(scan_id: str):
    principal = current_principal()
    detection_query = tenant_scope(
        CommercialDetection.query, CommercialDetection.organization_id, principal
    )
    detection = detection_query.filter_by(scan_id=scan_id).first_or_404()
    require_tenant_access(detection.organization_id, principal)
    analyses = ModuleAnalysis.query.filter_by(detection_id=detection.id).order_by(
        ModuleAnalysis.id.asc()
    ).all()
    assessment = RiskAssessment.query.filter_by(detection_id=detection.id).first()
    organization = db.session.get(Organization, detection.organization_id)
    audit_events = CommercialAuditLog.query.filter_by(
        organization_id=detection.organization_id,
        resource_type="detection",
        resource_id=detection.scan_id,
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
@permission_required("investigations.view")
def investigations():
    return _render(
        "commercial/investigations.html",
        active_section="investigations",
        page_title="Investigations",
        investigations_available=False,
        unavailable_reason="Case-management data and workflows are not implemented.",
    )


@commercial_bp.get("/audit-logs")
@permission_required("audit.view")
def audit_logs():
    principal = current_principal()
    filters = {
        "event": request.args.get("event", request.args.get("event_type", "")).strip(),
        "actor": request.args.get("actor", "").strip(),
        "organization": request.args.get("organization", "").strip(),
        "resource": request.args.get("resource", "").strip(),
        "result": request.args.get("result", "").strip().upper(),
        "date_from": request.args.get("date_from", "").strip(),
        "date_to": request.args.get("date_to", "").strip(),
    }
    query = tenant_scope(CommercialAuditLog.query, CommercialAuditLog.organization_id, principal)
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
@permission_required("api_credentials.view")
def api_management():
    principal = current_principal()
    filters = {
        "q": request.args.get("q", "").strip(),
        "organization": request.args.get("organization", "").strip(),
        "status": request.args.get("status", "").strip(),
    }
    query = tenant_scope(ApiCredential.query, ApiCredential.organization_id, principal)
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
            "masked_key": f"{credential.key_prefix}\u2026",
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
            "detections": tenant_scope(
                CommercialDetection.query, CommercialDetection.organization_id, principal
            ).count(),
            "audit_events": tenant_scope(
                CommercialAuditLog.query, CommercialAuditLog.organization_id, principal
            ).count(),
            "active_credentials": tenant_scope(
                ApiCredential.query, ApiCredential.organization_id, principal
            ).filter(ApiCredential.is_active.is_(True)).count(),
        },
        can_create_credentials=principal.can("api_credentials.create"),
        can_revoke_credentials=principal.can("api_credentials.revoke"),
    )


@commercial_bp.post("/api-management/credentials/create")
@permission_required("api_credentials.create")
@csrf_protected
def create_api_credential():
    principal = current_principal()
    organization = _active_mutation_organization(principal)
    name = request.form.get("name", "").strip()
    if not name or len(name) > 100:
        abort(400, description="Credential name must contain between 1 and 100 characters.")
    credential, raw_api_key = ApiCredential.issue(organization.id, name)
    db.session.add(credential)
    db.session.flush()
    record_commercial_event(
        "API_CREDENTIAL_CREATED",
        organization_id=organization.id,
        principal=principal,
        resource_type="api_credential",
        resource_id=str(credential.id),
    )
    db.session.commit()
    body = _render(
        "commercial/credential_issued.html",
        active_section="api_management",
        page_title="API Credential Issued",
        credential={
            "id": credential.id,
            "name": credential.name,
            "key_prefix": credential.key_prefix,
            "created_at": credential.created_at,
        },
        organization=organization,
        raw_api_key=raw_api_key,
    )
    return _no_store_response(body, 201)


@commercial_bp.post("/api-management/credentials/<int:credential_id>/revoke")
@permission_required("api_credentials.revoke")
@csrf_protected
def revoke_api_credential(credential_id: int):
    principal = current_principal()
    organization = _active_mutation_organization(principal)
    credential = tenant_scope(
        ApiCredential.query, ApiCredential.organization_id, principal
    ).filter(ApiCredential.id == credential_id).first()
    if credential is None:
        record_commercial_event(
            "UNAUTHORIZED_ACCESS_ATTEMPT",
            organization_id=organization.id,
            principal=principal,
            resource_type="api_credential",
            resource_id=str(credential_id),
        )
        db.session.commit()
        abort(404)
    if credential.organization_id != organization.id:
        abort(404)
    event_type = "API_CREDENTIAL_REVOKED"
    if credential.is_active:
        credential.is_active = False
    else:
        event_type = "API_CREDENTIAL_REVOKE_NOOP"
    record_commercial_event(
        event_type,
        organization_id=credential.organization_id,
        principal=principal,
        resource_type="api_credential",
        resource_id=str(credential.id),
    )
    db.session.commit()
    flash("API credential revoked.", "success")
    return redirect(url_for("commercial.api_management"))


@commercial_bp.get("/models")
@permission_required("models.view")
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
@permission_required("models.view")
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
@permission_required("system_health.view")
def system_health():
    principal = current_principal()
    modules = _module_statuses(principal)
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


@commercial_bp.post("/platform-context/<int:organization_id>")
@platform_admin_required
@csrf_protected
def select_platform_organization(organization_id: int):
    principal = current_principal()
    organization = Organization.query.filter_by(
        id=organization_id, is_active=True
    ).first_or_404()
    record_commercial_event(
        "PLATFORM_ORGANIZATION_CONTEXT_CHANGED",
        organization_id=organization.id,
        principal=principal,
        resource_type="organization",
        resource_id=str(organization.id),
    )
    session[PLATFORM_CONTEXT_KEY] = organization.id
    _invalidate_principal_cache()
    db.session.commit()
    next_url = safe_next_url(request.form.get("next"))
    return redirect(next_url or url_for("commercial.overview"))


@commercial_bp.post("/platform-context/clear")
@platform_admin_required
@csrf_protected
def clear_platform_organization():
    principal = current_principal()
    previous_organization_id = principal.tenant_id
    record_commercial_event(
        "PLATFORM_ORGANIZATION_CONTEXT_CHANGED",
        organization_id=previous_organization_id,
        principal=principal,
        resource_type="organization",
        resource_id=str(previous_organization_id) if previous_organization_id is not None else None,
    )
    session.pop(PLATFORM_CONTEXT_KEY, None)
    _invalidate_principal_cache()
    db.session.commit()
    next_url = safe_next_url(request.form.get("next"))
    return redirect(next_url or url_for("commercial.overview"))


@commercial_bp.get("/organizations")
@platform_admin_required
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
@platform_admin_required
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
                "full_name": user.full_name,
                "email": user.email,
                "role": canonical_role(user.role),
                "is_active": user.is_active,
                "setup_status": user.setup_status,
                "last_login_at": user.last_login_at,
            }
            for user in users
        ],
        credential_summaries=[
            {
                "id": credential.id,
                "name": credential.name,
                "masked_key": f"{credential.key_prefix}\u2026",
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
@permission_required("users.view")
def users():
    principal = current_principal()
    filters = {
        "q": request.args.get("q", "").strip(),
        "role": request.args.get("role", "").strip(),
        "status": request.args.get("status", "").strip(),
        "organization": request.args.get("organization", "").strip(),
    }
    query = tenant_scope(OrganizationUser.query, OrganizationUser.organization_id, principal)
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
            "full_name": user.full_name,
            "email": user.email,
            "role": canonical_role(user.role),
            "is_active": user.is_active,
            "setup_status": user.setup_status,
            "last_login_at": user.last_login_at,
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
        rbac_controls_available=True,
        can_create_users=principal.can("users.create"),
        can_assign_roles=principal.can("users.assign_roles"),
        can_disable_users=principal.can("users.disable"),
    )


@commercial_bp.post("/users/create")
@permission_required("users.create")
@csrf_protected
def create_user():
    principal = current_principal()
    if not principal.can("users.assign_roles"):
        abort(403)
    organization = _active_mutation_organization(principal)
    full_name = request.form.get("full_name", "").strip()
    email = normalize_email(request.form.get("email", ""))
    role = canonical_role(request.form.get("role", ""))
    if not full_name or len(full_name) > 160:
        abort(400, description="Full name must contain between 1 and 160 characters.")
    if not valid_email(email) or len(email) > 255:
        abort(400, description="Enter a valid email address.")
    if role not in ORGANIZATION_ROLES:
        abort(400, description="Select a valid organization role.")
    duplicate = OrganizationUser.query.filter(
        OrganizationUser.organization_id == organization.id,
        func.lower(OrganizationUser.email) == email,
    ).first()
    if duplicate is not None:
        abort(409, description="A user with that email already belongs to this organization.")

    temporary_password = _temporary_password()
    user = OrganizationUser(
        organization_id=organization.id,
        full_name=full_name,
        email=email,
        role=role,
        is_active=True,
        setup_status="setup_required",
    )
    user.set_password(temporary_password)
    db.session.add(user)
    db.session.flush()
    record_commercial_event(
        "USER_CREATED",
        organization_id=organization.id,
        principal=principal,
        resource_type="organization_user",
        resource_id=str(user.id),
    )
    record_commercial_event(
        "MEMBERSHIP_CREATED",
        organization_id=organization.id,
        principal=principal,
        resource_type="organization_user",
        resource_id=str(user.id),
    )
    db.session.commit()
    body = _render(
        "commercial/user_created.html",
        active_section="users",
        page_title="User Created",
        created_user={
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
            "role": canonical_role(user.role),
            "setup_status": user.setup_status,
        },
        organization=organization,
        temporary_password=temporary_password,
    )
    return _no_store_response(body, 201)


@commercial_bp.post("/users/<int:user_id>/role")
@permission_required("users.assign_roles")
@csrf_protected
def update_user_role(user_id: int):
    principal = current_principal()
    organization = _active_mutation_organization(principal)
    user = tenant_scope(
        OrganizationUser.query, OrganizationUser.organization_id, principal
    ).filter(OrganizationUser.id == user_id).first()
    if user is None:
        record_commercial_event(
            "UNAUTHORIZED_ACCESS_ATTEMPT",
            organization_id=organization.id,
            principal=principal,
            resource_type="organization_user",
            resource_id=str(user_id),
        )
        db.session.commit()
        abort(404)
    if user.organization_id != organization.id:
        abort(404)
    if principal.principal_type == "organization_user" and principal.id == user.id:
        abort(400, description="You cannot change your own role.")
    role = canonical_role(request.form.get("role", ""))
    if role not in ORGANIZATION_ROLES:
        abort(400, description="Select a valid organization role.")
    user.role = role
    user.invalidate_sessions()
    record_commercial_event(
        "USER_ROLE_CHANGED",
        organization_id=user.organization_id,
        principal=principal,
        resource_type="organization_user",
        resource_id=str(user.id),
    )
    db.session.commit()
    flash("User role updated.", "success")
    return redirect(url_for("commercial.users"))


@commercial_bp.post("/users/<int:user_id>/status")
@permission_required("users.disable")
@csrf_protected
def update_user_status(user_id: int):
    principal = current_principal()
    organization = _active_mutation_organization(principal)
    user = tenant_scope(
        OrganizationUser.query, OrganizationUser.organization_id, principal
    ).filter(OrganizationUser.id == user_id).first()
    if user is None:
        record_commercial_event(
            "UNAUTHORIZED_ACCESS_ATTEMPT",
            organization_id=organization.id,
            principal=principal,
            resource_type="organization_user",
            resource_id=str(user_id),
        )
        db.session.commit()
        abort(404)
    if user.organization_id != organization.id:
        abort(404)
    if principal.principal_type == "organization_user" and principal.id == user.id:
        abort(400, description="You cannot change your own account status.")
    requested_status = request.form.get("status", "").strip().casefold()
    if requested_status not in {"active", "inactive"}:
        abort(400, description="Select a valid account status.")
    user.is_active = requested_status == "active"
    user.invalidate_sessions()
    record_commercial_event(
        "USER_ENABLED" if user.is_active else "USER_DISABLED",
        organization_id=user.organization_id,
        principal=principal,
        resource_type="organization_user",
        resource_id=str(user.id),
    )
    if not user.is_active:
        record_commercial_event(
            "MEMBERSHIP_DISABLED",
            organization_id=user.organization_id,
            principal=principal,
            resource_type="organization_user",
            resource_id=str(user.id),
        )
    db.session.commit()
    flash("User status updated.", "success")
    return redirect(url_for("commercial.users"))


@commercial_bp.get("/settings")
@permission_required("settings.view")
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
