from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from time import monotonic

import joblib
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, session, url_for
from sqlalchemy import func

from app.extensions import db
from app.models import AdminUser, AuditLog, DetectionResult
from app.security.csrf import csrf_protected
from app.security.passwords import password_hash_matches
from app.security.rbac import clear_admin_identity, is_platform_admin_role, safe_next_url

admin_bp = Blueprint("admin", __name__)
_attempts: dict[str, list[float]] = {}

def audit(event_type: str, description: str, admin_id: int | None = None) -> None:
    db.session.add(AuditLog(admin_id=admin_id, event_type=event_type, description=description, ip_address=request.remote_addr))
    db.session.commit()

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        admin_id = session.get("admin_user_id")
        user = db.session.get(AdminUser, admin_id) if admin_id is not None else None
        session_version = session.get("admin_auth_version")
        if (
            user is None
            or not user.is_active
            or not is_platform_admin_role(user.role)
            or session_version != user.auth_version
        ):
            clear_admin_identity(); return redirect(url_for("admin.login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def _safe_next_url(target: str | None) -> str | None:
    return safe_next_url(target)

@admin_bp.route("/login", methods=["GET", "POST"])
@csrf_protected
def login():
    if request.method == "POST":
        ip = request.remote_addr or "unknown"; now = monotonic(); recent = [value for value in _attempts.get(ip, []) if now - value < 300]
        if len(recent) >= 5:
            flash("Too many login attempts. Try again later.", "error"); return render_template("admin/login.html"), 429
        username = request.form.get("username", "").strip(); password = request.form.get("password", "")
        user = AdminUser.query.filter_by(username=username).first()
        password_matches = password_hash_matches(
            user.password_hash if user is not None else None,
            password,
        )
        if (
            user is None
            or not user.is_active
            or not is_platform_admin_role(user.role)
            or not password_matches
        ):
            _attempts[ip] = recent + [now]; audit("ADMIN_LOGIN_FAILED", "Failed administrator login attempt."); flash("Invalid administrator credentials.", "error"); return render_template("admin/login.html"), 401
        session.clear(); session.permanent = True; session["admin_user_id"] = user.id; session["admin_username"] = user.username; session["admin_auth_version"] = user.auth_version; user.last_login = datetime.now(timezone.utc); db.session.commit(); audit("ADMIN_LOGIN_SUCCESS", "Administrator login successful.", user.id)
        return redirect(_safe_next_url(request.args.get("next")) or url_for("admin.dashboard"))
    return render_template("admin/login.html")

@admin_bp.get("/")
@admin_bp.get("/dashboard")
@login_required
def dashboard():
    total = DetectionResult.query.count(); deepfake = DetectionResult.query.filter_by(prediction="deepfake").count(); real = DetectionResult.query.filter_by(prediction="real").count()
    return render_template("admin/dashboard.html", total=total, deepfake=deepfake, real=real, review_candidates=deepfake, recent=DetectionResult.query.order_by(DetectionResult.created_at.desc()).limit(6).all(), events=AuditLog.query.order_by(AuditLog.created_at.desc()).limit(6).all(), model_available=Path(current_app.config["MODEL_PATH"]).exists())

@admin_bp.get("/detections")
@login_required
def detections():
    query = DetectionResult.query
    prediction = request.args.get("prediction", ""); search = request.args.get("q", "").strip()
    if prediction: query = query.filter_by(prediction=prediction)
    if search: query = query.filter(DetectionResult.filename.ilike(f"%{search}%"))
    page = request.args.get("page", 1, type=int)
    return render_template("admin/detections.html", records=query.order_by(DetectionResult.created_at.desc()).paginate(page=page, per_page=20, error_out=False), prediction=prediction, search=search)

@admin_bp.get("/detections/<int:detection_id>")
@login_required
def detection_detail(detection_id: int):
    record = db.session.get(DetectionResult, detection_id)
    if record is None: abort(404)
    return render_template("admin/detection_detail.html", record=record)

@admin_bp.get("/audit-logs")
@login_required
def audit_logs():
    event_type = request.args.get("event_type", ""); query = AuditLog.query
    if event_type: query = query.filter_by(event_type=event_type)
    return render_template("admin/audit_logs.html", logs=query.order_by(AuditLog.created_at.desc()).limit(200).all(), event_type=event_type)

@admin_bp.get("/models")
@login_required
def models():
    path = Path(current_app.config["MODEL_PATH"]); metadata = None
    if path.exists():
        try: metadata = getattr(joblib.load(path), "deepshield_metadata", None)
        except Exception: metadata = {"load_error": "Model artifact could not be read."}
    return render_template("admin/models.html", model_path=path, metadata=metadata)

@admin_bp.get("/system")
@login_required
def system():
    database_ok = True
    try: db.session.execute(db.text("SELECT 1"))
    except Exception: database_ok = False
    return render_template("admin/system.html", database_ok=database_ok, model_available=Path(current_app.config["MODEL_PATH"]).exists(), storage_ok=Path(current_app.config["UPLOAD_FOLDER"]).exists())

@admin_bp.post("/logout")
@login_required
@csrf_protected
def logout():
    admin_id = session.get("admin_user_id")
    user = db.session.get(AdminUser, admin_id) if admin_id is not None else None
    if user is not None:
        user.invalidate_sessions()
    audit("ADMIN_LOGOUT", "Administrator logged out.", admin_id)
    session.clear()
    return redirect(url_for("admin.login"))
