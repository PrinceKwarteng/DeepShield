from datetime import datetime, timezone

from app.extensions import db
from werkzeug.security import check_password_hash, generate_password_hash
import hashlib
import secrets


class DetectionResult(db.Model):
    __tablename__ = "detection_results"

    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    prediction = db.Column(db.String(32), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    threat_level = db.Column(db.String(16), nullable=True)
    model_version = db.Column(db.String(64), nullable=True)
    scan_id = db.Column(db.String(36), nullable=True, unique=True)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    def __repr__(self) -> str:
        return f"<DetectionResult {self.filename} {self.prediction}>"


class AdminUser(db.Model):
    __tablename__ = "admin_users"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(255), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(32), nullable=False, default="platform_admin")
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    auth_version = db.Column(db.Integer, nullable=False, default=1)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    last_login = db.Column(db.DateTime, nullable=True)
    audit_logs = db.relationship("AuditLog", back_populates="admin", lazy=True)

    def set_password(self, password: str) -> None:
        had_password = bool(self.password_hash)
        self.password_hash = generate_password_hash(password)
        if had_password:
            self.invalidate_sessions()

    def check_password(self, password: str) -> bool:
        return check_password_hash(self.password_hash, password)

    def invalidate_sessions(self) -> None:
        self.auth_version = (self.auth_version or 0) + 1


class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    admin_id = db.Column(db.Integer, db.ForeignKey("admin_users.id"), nullable=True)
    event_type = db.Column(db.String(64), nullable=False, index=True)
    description = db.Column(db.String(512), nullable=False)
    ip_address = db.Column(db.String(64), nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), index=True)
    admin = db.relationship("AdminUser", back_populates="audit_logs")


class Organization(db.Model):
    __tablename__ = "organizations"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(160), nullable=False)
    slug = db.Column(db.String(80), nullable=False, unique=True, index=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (
        db.Index("uq_organizations_slug_ci", db.func.lower(slug), unique=True),
    )


class OrganizationUser(db.Model):
    __tablename__ = "organization_users"
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey("organizations.id"), nullable=False, index=True)
    full_name = db.Column(db.String(160), nullable=False, default="")
    email = db.Column(db.String(255), nullable=False)
    password_hash = db.Column(db.String(255), nullable=True)
    role = db.Column(db.String(32), nullable=False, default="read_only")
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    setup_status = db.Column(db.String(32), nullable=False, default="invitation_pending")
    auth_version = db.Column(db.Integer, nullable=False, default=1)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
    last_login_at = db.Column(db.DateTime, nullable=True)
    organization = db.relationship("Organization", lazy="joined")
    __table_args__ = (
        db.UniqueConstraint("organization_id", "email", name="uq_org_user_email"),
        db.Index(
            "uq_org_user_email_ci",
            organization_id,
            db.func.lower(email),
            unique=True,
        ),
    )

    def set_password(self, password: str) -> None:
        had_password = bool(self.password_hash)
        self.password_hash = generate_password_hash(password)
        if had_password:
            self.invalidate_sessions()

    def check_password(self, password: str) -> bool:
        return bool(self.password_hash) and check_password_hash(self.password_hash, password)

    def invalidate_sessions(self) -> None:
        self.auth_version = (self.auth_version or 0) + 1


class CommercialDetection(db.Model):
    __tablename__ = "commercial_detections"
    id = db.Column(db.Integer, primary_key=True)
    scan_id = db.Column(db.String(36), nullable=False, unique=True, index=True)
    organization_id = db.Column(db.Integer, db.ForeignKey("organizations.id"), nullable=False, index=True)
    media_type = db.Column(db.String(32), nullable=False)
    status = db.Column(db.String(40), nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), index=True)


class ModuleAnalysis(db.Model):
    __tablename__ = "module_analyses"
    id = db.Column(db.Integer, primary_key=True)
    detection_id = db.Column(db.Integer, db.ForeignKey("commercial_detections.id"), nullable=False, index=True)
    module_type = db.Column(db.String(40), nullable=False)
    available = db.Column(db.Boolean, nullable=False)
    status = db.Column(db.String(40), nullable=False)
    outcome = db.Column(db.String(40))
    confidence = db.Column(db.Float)
    model_version = db.Column(db.String(80))


class RiskAssessment(db.Model):
    __tablename__ = "risk_assessments"
    id = db.Column(db.Integer, primary_key=True)
    detection_id = db.Column(db.Integer, db.ForeignKey("commercial_detections.id"), nullable=False, unique=True)
    level = db.Column(db.String(32))
    score = db.Column(db.Float)
    status = db.Column(db.String(40), nullable=False)
    strategy_version = db.Column(db.String(64), nullable=False)


class ModelVersion(db.Model):
    __tablename__ = "model_versions"
    id = db.Column(db.Integer, primary_key=True)
    model_id = db.Column(db.String(100), nullable=False)
    model_name = db.Column(db.String(160), nullable=False)
    model_type = db.Column(db.String(40), nullable=False)
    version = db.Column(db.String(64), nullable=False)
    task = db.Column(db.String(100), nullable=False)
    status = db.Column(db.String(32), nullable=False)
    artifact_reference = db.Column(db.String(512))
    validation_metrics = db.Column(db.JSON)
    preprocessing_version = db.Column(db.String(64))
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    deployed_at = db.Column(db.DateTime)
    __table_args__ = (db.UniqueConstraint("model_id", "version", name="uq_model_version"),)


class ApiCredential(db.Model):
    __tablename__ = "api_credentials"
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey("organizations.id"), nullable=False, index=True)
    name = db.Column(db.String(100), nullable=False)
    key_prefix = db.Column(db.String(12), nullable=False, index=True)
    key_hash = db.Column(db.String(64), nullable=False, unique=True)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    last_used_at = db.Column(db.DateTime)

    @staticmethod
    def hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    @classmethod
    def issue(cls, organization_id: int, name: str):
        raw_key = "ds_" + secrets.token_urlsafe(32)
        return cls(organization_id=organization_id, name=name, key_prefix=raw_key[:12], key_hash=cls.hash_key(raw_key)), raw_key

    def matches(self, raw_key: str) -> bool:
        return secrets.compare_digest(self.key_hash, self.hash_key(raw_key))


class CommercialAuditLog(db.Model):
    __tablename__ = "commercial_audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey("organizations.id"), nullable=True, index=True)
    actor_type = db.Column(db.String(32), nullable=False)
    actor_id = db.Column(db.String(80))
    event_type = db.Column(db.String(64), nullable=False, index=True)
    resource_type = db.Column(db.String(64))
    resource_id = db.Column(db.String(80))
    ip_address = db.Column(db.String(64))
    created_at = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc), index=True)
