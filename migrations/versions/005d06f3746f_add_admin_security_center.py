"""add admin security center

Revision ID: 005d06f3746f
Revises:
"""
from alembic import op
import sqlalchemy as sa

revision = "005d06f3746f"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())
    if "admin_users" not in tables:
        op.create_table("admin_users", sa.Column("id", sa.Integer, primary_key=True), sa.Column("username", sa.String(80), nullable=False, unique=True), sa.Column("email", sa.String(255), nullable=False, unique=True), sa.Column("password_hash", sa.String(255), nullable=False), sa.Column("role", sa.String(32), nullable=False), sa.Column("is_active", sa.Boolean, nullable=False), sa.Column("created_at", sa.DateTime, nullable=False), sa.Column("last_login", sa.DateTime))
        op.create_index("ix_admin_users_username", "admin_users", ["username"], unique=True)
    if "audit_logs" not in tables:
        op.create_table("audit_logs", sa.Column("id", sa.Integer, primary_key=True), sa.Column("admin_id", sa.Integer, sa.ForeignKey("admin_users.id")), sa.Column("event_type", sa.String(64), nullable=False), sa.Column("description", sa.String(512), nullable=False), sa.Column("ip_address", sa.String(64)), sa.Column("created_at", sa.DateTime, nullable=False))
        op.create_index("ix_audit_logs_created_at", "audit_logs", ["created_at"])
        op.create_index("ix_audit_logs_event_type", "audit_logs", ["event_type"])
    columns = {column["name"] for column in sa.inspect(bind).get_columns("detection_results")}
    with op.batch_alter_table("detection_results") as batch:
        if "threat_level" not in columns: batch.add_column(sa.Column("threat_level", sa.String(16)))
        if "model_version" not in columns: batch.add_column(sa.Column("model_version", sa.String(64)))
        if "scan_id" not in columns: batch.add_column(sa.Column("scan_id", sa.String(36)))
    indexes = {index["name"] for index in sa.inspect(bind).get_indexes("detection_results")}
    if "uq_detection_results_scan_id" not in indexes:
        op.create_index("uq_detection_results_scan_id", "detection_results", ["scan_id"], unique=True)


def downgrade():
    op.drop_index("uq_detection_results_scan_id", table_name="detection_results")
    with op.batch_alter_table("detection_results") as batch:
        batch.drop_column("scan_id"); batch.drop_column("model_version"); batch.drop_column("threat_level")
    op.drop_table("audit_logs"); op.drop_table("admin_users")
