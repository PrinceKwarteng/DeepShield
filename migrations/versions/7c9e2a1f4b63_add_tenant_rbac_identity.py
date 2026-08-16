"""add tenant RBAC identity fields

Revision ID: 7c9e2a1f4b63
Revises: b41c0a2d9f10
"""

from alembic import op
import sqlalchemy as sa


revision = "7c9e2a1f4b63"
down_revision = "b41c0a2d9f10"
branch_labels = None
depends_on = None


def _fail_on_normalized_identity_collisions(bind) -> None:
    slug_collision = bind.execute(
        sa.text(
            """
            SELECT lower(trim(slug)) AS normalized_value
            FROM organizations
            GROUP BY lower(trim(slug))
            HAVING count(*) > 1
            """
        )
    ).first()
    if slug_collision is not None:
        raise RuntimeError(
            "Cannot migrate tenant RBAC: organization slugs collide "
            "after case-insensitive normalization."
        )

    email_collision = bind.execute(
        sa.text(
            """
            SELECT organization_id, lower(trim(email)) AS normalized_value
            FROM organization_users
            GROUP BY organization_id, lower(trim(email))
            HAVING count(*) > 1
            """
        )
    ).first()
    if email_collision is not None:
        raise RuntimeError(
            "Cannot migrate tenant RBAC: organization-user emails collide "
            "after case-insensitive normalization."
        )


def upgrade():
    bind = op.get_bind()
    _fail_on_normalized_identity_collisions(bind)
    op.execute(sa.text("UPDATE organizations SET slug = lower(trim(slug))"))
    op.execute(sa.text("UPDATE organization_users SET email = lower(trim(email))"))
    with op.batch_alter_table("admin_users") as batch:
        batch.add_column(sa.Column("auth_version", sa.Integer(), nullable=False, server_default="1"))
    op.execute(
        sa.text("UPDATE admin_users SET role = 'platform_admin' WHERE lower(role) = 'admin'")
    )

    with op.batch_alter_table("organization_users") as batch:
        batch.add_column(sa.Column("full_name", sa.String(length=160), nullable=True))
        batch.add_column(sa.Column("password_hash", sa.String(length=255), nullable=True))
        batch.add_column(sa.Column("setup_status", sa.String(length=32), nullable=True))
        batch.add_column(sa.Column("auth_version", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("created_at", sa.DateTime(), nullable=True))
        batch.add_column(sa.Column("updated_at", sa.DateTime(), nullable=True))
        batch.add_column(sa.Column("last_login_at", sa.DateTime(), nullable=True))

    op.execute(
        sa.text(
            """
            UPDATE organization_users
            SET full_name = '',
                setup_status = 'invitation_pending',
                auth_version = 1,
                created_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP,
                role = CASE lower(role)
                    WHEN 'organization_admin' THEN 'organization_admin'
                    WHEN 'security_manager' THEN 'security_manager'
                    WHEN 'security_analyst' THEN 'security_analyst'
                    WHEN 'analyst' THEN 'security_analyst'
                    WHEN 'auditor' THEN 'auditor'
                    WHEN 'api_operator' THEN 'api_operator'
                    WHEN 'read_only' THEN 'read_only'
                    ELSE 'read_only'
                END
            """
        )
    )

    with op.batch_alter_table("organization_users") as batch:
        batch.alter_column("full_name", existing_type=sa.String(length=160), nullable=False)
        batch.alter_column("setup_status", existing_type=sa.String(length=32), nullable=False)
        batch.alter_column("auth_version", existing_type=sa.Integer(), nullable=False)
        batch.alter_column("created_at", existing_type=sa.DateTime(), nullable=False)
        batch.alter_column("updated_at", existing_type=sa.DateTime(), nullable=False)

    with op.batch_alter_table("commercial_audit_logs") as batch:
        batch.alter_column(
            "organization_id",
            existing_type=sa.Integer(),
            nullable=True,
        )

    # SQLite batch alteration rebuilds tables and cannot reflect expression
    # indexes, so create both normalized identity constraints after all batch work.
    op.create_index(
        "uq_organizations_slug_ci",
        "organizations",
        [sa.text("lower(slug)")],
        unique=True,
    )
    op.create_index(
        "uq_org_user_email_ci",
        "organization_users",
        ["organization_id", sa.text("lower(email)")],
        unique=True,
    )


def downgrade():
    op.drop_index("uq_org_user_email_ci", table_name="organization_users")
    op.drop_index("uq_organizations_slug_ci", table_name="organizations")
    op.execute(
        sa.text("UPDATE admin_users SET role = 'admin' WHERE role = 'platform_admin'")
    )
    op.execute(
        sa.text(
            """
            UPDATE organization_users
            SET role = CASE role
                WHEN 'security_analyst' THEN 'analyst'
                ELSE role
            END
            """
        )
    )
    # Keep organization_id nullable on downgrade. Post-upgrade global platform and
    # failed-login audit rows can legitimately have no tenant; restoring NOT NULL
    # would require deleting audit evidence or inventing a tenant association.
    with op.batch_alter_table("organization_users") as batch:
        batch.drop_column("last_login_at")
        batch.drop_column("updated_at")
        batch.drop_column("created_at")
        batch.drop_column("auth_version")
        batch.drop_column("setup_status")
        batch.drop_column("password_hash")
        batch.drop_column("full_name")
    with op.batch_alter_table("admin_users") as batch:
        batch.drop_column("auth_version")
