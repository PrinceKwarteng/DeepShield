"""add commercial multimodal foundation

Revision ID: b41c0a2d9f10
Revises: 005d06f3746f
"""
from alembic import op
import sqlalchemy as sa

revision = "b41c0a2d9f10"
down_revision = "005d06f3746f"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("organizations", sa.Column("id", sa.Integer, primary_key=True), sa.Column("name", sa.String(160), nullable=False), sa.Column("slug", sa.String(80), nullable=False), sa.Column("is_active", sa.Boolean, nullable=False), sa.Column("created_at", sa.DateTime, nullable=False))
    op.create_index("ix_organizations_slug", "organizations", ["slug"], unique=True)
    op.create_table("organization_users", sa.Column("id", sa.Integer, primary_key=True), sa.Column("organization_id", sa.Integer, sa.ForeignKey("organizations.id"), nullable=False), sa.Column("email", sa.String(255), nullable=False), sa.Column("role", sa.String(32), nullable=False), sa.Column("is_active", sa.Boolean, nullable=False), sa.UniqueConstraint("organization_id", "email", name="uq_org_user_email"))
    op.create_index("ix_organization_users_organization_id", "organization_users", ["organization_id"])
    op.create_table("commercial_detections", sa.Column("id", sa.Integer, primary_key=True), sa.Column("scan_id", sa.String(36), nullable=False), sa.Column("organization_id", sa.Integer, sa.ForeignKey("organizations.id"), nullable=False), sa.Column("media_type", sa.String(32), nullable=False), sa.Column("status", sa.String(40), nullable=False), sa.Column("created_at", sa.DateTime, nullable=False))
    op.create_index("ix_commercial_detections_scan_id", "commercial_detections", ["scan_id"], unique=True); op.create_index("ix_commercial_detections_organization_id", "commercial_detections", ["organization_id"]); op.create_index("ix_commercial_detections_created_at", "commercial_detections", ["created_at"])
    op.create_table("module_analyses", sa.Column("id", sa.Integer, primary_key=True), sa.Column("detection_id", sa.Integer, sa.ForeignKey("commercial_detections.id"), nullable=False), sa.Column("module_type", sa.String(40), nullable=False), sa.Column("available", sa.Boolean, nullable=False), sa.Column("status", sa.String(40), nullable=False), sa.Column("outcome", sa.String(40)), sa.Column("confidence", sa.Float), sa.Column("model_version", sa.String(80)))
    op.create_index("ix_module_analyses_detection_id", "module_analyses", ["detection_id"])
    op.create_table("risk_assessments", sa.Column("id", sa.Integer, primary_key=True), sa.Column("detection_id", sa.Integer, sa.ForeignKey("commercial_detections.id"), nullable=False, unique=True), sa.Column("level", sa.String(32)), sa.Column("score", sa.Float), sa.Column("status", sa.String(40), nullable=False), sa.Column("strategy_version", sa.String(64), nullable=False))
    op.create_table("model_versions", sa.Column("id", sa.Integer, primary_key=True), sa.Column("model_id", sa.String(100), nullable=False), sa.Column("model_name", sa.String(160), nullable=False), sa.Column("model_type", sa.String(40), nullable=False), sa.Column("version", sa.String(64), nullable=False), sa.Column("task", sa.String(100), nullable=False), sa.Column("status", sa.String(32), nullable=False), sa.Column("artifact_reference", sa.String(512)), sa.Column("validation_metrics", sa.JSON), sa.Column("preprocessing_version", sa.String(64)), sa.Column("created_at", sa.DateTime, nullable=False), sa.Column("deployed_at", sa.DateTime), sa.UniqueConstraint("model_id", "version", name="uq_model_version"))
    op.create_table("api_credentials", sa.Column("id", sa.Integer, primary_key=True), sa.Column("organization_id", sa.Integer, sa.ForeignKey("organizations.id"), nullable=False), sa.Column("name", sa.String(100), nullable=False), sa.Column("key_prefix", sa.String(12), nullable=False), sa.Column("key_hash", sa.String(64), nullable=False, unique=True), sa.Column("is_active", sa.Boolean, nullable=False), sa.Column("created_at", sa.DateTime, nullable=False), sa.Column("last_used_at", sa.DateTime)); op.create_index("ix_api_credentials_organization_id", "api_credentials", ["organization_id"]); op.create_index("ix_api_credentials_key_prefix", "api_credentials", ["key_prefix"])
    op.create_table("commercial_audit_logs", sa.Column("id", sa.Integer, primary_key=True), sa.Column("organization_id", sa.Integer, sa.ForeignKey("organizations.id"), nullable=False), sa.Column("actor_type", sa.String(32), nullable=False), sa.Column("actor_id", sa.String(80)), sa.Column("event_type", sa.String(64), nullable=False), sa.Column("resource_type", sa.String(64)), sa.Column("resource_id", sa.String(80)), sa.Column("ip_address", sa.String(64)), sa.Column("created_at", sa.DateTime, nullable=False)); op.create_index("ix_commercial_audit_logs_organization_id", "commercial_audit_logs", ["organization_id"]); op.create_index("ix_commercial_audit_logs_event_type", "commercial_audit_logs", ["event_type"]); op.create_index("ix_commercial_audit_logs_created_at", "commercial_audit_logs", ["created_at"])


def downgrade():
    for table in ("commercial_audit_logs", "api_credentials", "model_versions", "risk_assessments", "module_analyses", "commercial_detections", "organization_users", "organizations"):
        op.drop_table(table)
