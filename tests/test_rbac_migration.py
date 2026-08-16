import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.exc import IntegrityError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REVISION_PATHS = (
    PROJECT_ROOT / "migrations/versions/005d06f3746f_add_admin_security_center.py",
    PROJECT_ROOT / "migrations/versions/b41c0a2d9f10_add_commercial_multimodal_foundation.py",
    PROJECT_ROOT / "migrations/versions/7c9e2a1f4b63_add_tenant_rbac_identity.py",
)


def load_revision(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def b41_database():
    engine = sa.create_engine("sqlite:///:memory:")
    connection = engine.connect()
    connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    connection.exec_driver_sql(
        """
        CREATE TABLE detection_results (
            id INTEGER PRIMARY KEY,
            filename VARCHAR(255) NOT NULL,
            prediction VARCHAR(32) NOT NULL,
            confidence FLOAT NOT NULL,
            created_at DATETIME NOT NULL
        )
        """
    )
    operations = Operations(MigrationContext.configure(connection))
    revisions = [
        load_revision(path, f"test_migration_{index}")
        for index, path in enumerate(REVISION_PATHS)
    ]
    for revision in revisions[:2]:
        revision.op = operations
        revision.upgrade()
    target_revision = revisions[2]
    target_revision.op = operations

    assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
    yield connection, target_revision

    connection.close()
    engine.dispose()


def seed_populated_b41(connection):
    connection.execute(
        sa.text(
            """
            INSERT INTO admin_users
                (id, username, email, password_hash, role, is_active, created_at)
            VALUES
                (1, 'legacy-admin', 'admin@example.test', 'legacy-hash', 'ADMIN', 1, CURRENT_TIMESTAMP),
                (2, 'legacy-reader', 'reader@example.test', 'legacy-hash', 'read_only', 1, CURRENT_TIMESTAMP)
            """
        )
    )
    connection.execute(
        sa.text(
            """
            INSERT INTO organizations (id, name, slug, is_active, created_at)
            VALUES
                (1, 'Alpha Credit', ' Alpha-Credit ', 1, CURRENT_TIMESTAMP),
                (2, 'Beta Bank', ' BETA-BANK ', 1, CURRENT_TIMESTAMP)
            """
        )
    )
    connection.execute(
        sa.text(
            """
            INSERT INTO organization_users
                (id, organization_id, email, role, is_active)
            VALUES
                (1, 1, ' Analyst@Example.TEST ', 'Analyst', 1),
                (2, 1, ' Manager@Example.TEST ', 'SECURITY_MANAGER', 1),
                (3, 2, ' Legacy@Example.TEST ', 'custom_legacy_role', 1),
                (4, 2, ' analyst@example.test ', 'auditor', 1)
            """
        )
    )
    connection.execute(
        sa.text(
            """
            INSERT INTO commercial_audit_logs
                (id, organization_id, actor_type, actor_id, event_type, created_at)
            VALUES
                (1, 1, 'api_credential', '1', 'LEGACY_EVENT', CURRENT_TIMESTAMP)
            """
        )
    )


def functional_indexes(connection):
    rows = connection.execute(
        sa.text(
            """
            SELECT name, sql
            FROM sqlite_master
            WHERE type = 'index'
              AND name IN ('uq_organizations_slug_ci', 'uq_org_user_email_ci')
            ORDER BY name
            """
        )
    ).all()
    return {name: sql for name, sql in rows}


def assert_integrity_error(connection, statement, parameters=None):
    with pytest.raises(IntegrityError):
        with connection.begin_nested():
            connection.execute(sa.text(statement), parameters or {})


def test_populated_b41_upgrade_normalizes_accounts_and_enforces_identity_indexes(b41_database):
    connection, revision = b41_database
    seed_populated_b41(connection)

    revision.upgrade()

    assert connection.execute(
        sa.text("SELECT id, slug FROM organizations ORDER BY id")
    ).all() == [(1, "alpha-credit"), (2, "beta-bank")]
    assert connection.execute(
        sa.text("SELECT id, email, role FROM organization_users ORDER BY id")
    ).all() == [
        (1, "analyst@example.test", "security_analyst"),
        (2, "manager@example.test", "security_manager"),
        (3, "legacy@example.test", "read_only"),
        (4, "analyst@example.test", "auditor"),
    ]
    assert connection.execute(
        sa.text("SELECT id, role, auth_version FROM admin_users ORDER BY id")
    ).all() == [
        (1, "platform_admin", 1),
        (2, "read_only", 1),
    ]

    account_defaults = connection.execute(
        sa.text(
            """
            SELECT full_name, password_hash, setup_status, auth_version,
                   created_at IS NOT NULL, updated_at IS NOT NULL, last_login_at
            FROM organization_users
            ORDER BY id
            """
        )
    ).all()
    assert account_defaults == [
        ("", None, "invitation_pending", 1, 1, 1, None),
        ("", None, "invitation_pending", 1, 1, 1, None),
        ("", None, "invitation_pending", 1, 1, 1, None),
        ("", None, "invitation_pending", 1, 1, 1, None),
    ]

    indexes = functional_indexes(connection)
    assert set(indexes) == {"uq_organizations_slug_ci", "uq_org_user_email_ci"}
    assert "UNIQUE INDEX" in indexes["uq_organizations_slug_ci"].upper()
    assert "LOWER(SLUG)" in indexes["uq_organizations_slug_ci"].upper()
    assert "UNIQUE INDEX" in indexes["uq_org_user_email_ci"].upper()
    assert "ORGANIZATION_ID" in indexes["uq_org_user_email_ci"].upper()
    assert "LOWER(EMAIL)" in indexes["uq_org_user_email_ci"].upper()

    assert_integrity_error(
        connection,
        """
        INSERT INTO organizations (name, slug, is_active, created_at)
        VALUES ('Collision', 'ALPHA-CREDIT', 1, CURRENT_TIMESTAMP)
        """,
    )
    assert_integrity_error(
        connection,
        """
        INSERT INTO organization_users
            (organization_id, full_name, email, role, is_active, setup_status,
             auth_version, created_at, updated_at)
        VALUES
            (1, 'Collision', 'ANALYST@EXAMPLE.TEST', 'read_only', 1, 'active',
             1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        """,
    )
    assert connection.execute(sa.text("SELECT count(*) FROM organizations")).scalar_one() == 2
    assert connection.execute(sa.text("SELECT count(*) FROM organization_users")).scalar_one() == 4


def test_upgrade_preserves_foreign_keys_and_downgrade_preserves_global_audit(b41_database):
    connection, revision = b41_database
    seed_populated_b41(connection)
    revision.upgrade()

    organization_user_fks = connection.exec_driver_sql(
        "PRAGMA foreign_key_list(organization_users)"
    ).all()
    audit_fks = connection.exec_driver_sql(
        "PRAGMA foreign_key_list(commercial_audit_logs)"
    ).all()
    assert any(row[2:5] == ("organizations", "organization_id", "id") for row in organization_user_fks)
    assert any(row[2:5] == ("organizations", "organization_id", "id") for row in audit_fks)
    assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []

    assert_integrity_error(
        connection,
        """
        INSERT INTO commercial_audit_logs
            (organization_id, actor_type, event_type, created_at)
        VALUES (999999, 'anonymous', 'INVALID_ORG', CURRENT_TIMESTAMP)
        """,
    )
    connection.execute(
        sa.text(
            """
            INSERT INTO commercial_audit_logs
                (id, organization_id, actor_type, event_type, created_at)
            VALUES (2, NULL, 'anonymous', 'COMMERCIAL_LOGIN_FAILED', CURRENT_TIMESTAMP)
            """
        )
    )

    revision.downgrade()

    assert connection.execute(
        sa.text("SELECT id, organization_id, event_type FROM commercial_audit_logs ORDER BY id")
    ).all() == [
        (1, 1, "LEGACY_EVENT"),
        (2, None, "COMMERCIAL_LOGIN_FAILED"),
    ]
    audit_columns = {
        column[1]: column for column in connection.exec_driver_sql(
            "PRAGMA table_info(commercial_audit_logs)"
        ).all()
    }
    assert audit_columns["organization_id"][3] == 0
    assert "auth_version" not in {
        column["name"] for column in sa.inspect(connection).get_columns("admin_users")
    }
    assert {
        "full_name",
        "password_hash",
        "setup_status",
        "auth_version",
        "created_at",
        "updated_at",
        "last_login_at",
    }.isdisjoint(
        {column["name"] for column in sa.inspect(connection).get_columns("organization_users")}
    )
    assert functional_indexes(connection) == {}
    assert connection.execute(
        sa.text("SELECT id, role FROM admin_users ORDER BY id")
    ).all() == [(1, "admin"), (2, "read_only")]
    assert connection.execute(
        sa.text("SELECT id, role FROM organization_users ORDER BY id")
    ).all() == [(1, "analyst"), (2, "security_manager"), (3, "read_only"), (4, "auditor")]
    assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []


@pytest.mark.parametrize(
    ("collision", "message"),
    (
        ("slug", "organization slugs collide"),
        ("email", "organization-user emails collide"),
    ),
)
def test_normalized_identity_collision_fails_before_schema_or_data_changes(
    b41_database,
    collision,
    message,
):
    connection, revision = b41_database
    connection.execute(
        sa.text(
            """
            INSERT INTO organizations (id, name, slug, is_active, created_at)
            VALUES
                (1, 'Alpha One', 'Alpha', 1, CURRENT_TIMESTAMP),
                (2, 'Alpha Two', :second_slug, 1, CURRENT_TIMESTAMP)
            """
        ),
        {"second_slug": " alpha " if collision == "slug" else "Beta"},
    )
    connection.execute(
        sa.text(
            """
            INSERT INTO organization_users
                (id, organization_id, email, role, is_active)
            VALUES
                (1, 1, 'User@Example.test', 'analyst', 1),
                (2, :second_organization, :second_email, 'auditor', 1)
            """
        ),
        {
            "second_organization": 1 if collision == "email" else 2,
            "second_email": " user@example.TEST " if collision == "email" else "other@example.test",
        },
    )
    organizations_before = connection.execute(
        sa.text("SELECT id, name, slug FROM organizations ORDER BY id")
    ).all()
    users_before = connection.execute(
        sa.text("SELECT id, organization_id, email, role FROM organization_users ORDER BY id")
    ).all()

    with pytest.raises(RuntimeError, match=message):
        revision.upgrade()

    assert connection.execute(
        sa.text("SELECT id, name, slug FROM organizations ORDER BY id")
    ).all() == organizations_before
    assert connection.execute(
        sa.text("SELECT id, organization_id, email, role FROM organization_users ORDER BY id")
    ).all() == users_before
    assert functional_indexes(connection) == {}
    assert "auth_version" not in {
        column["name"] for column in sa.inspect(connection).get_columns("admin_users")
    }
    assert "full_name" not in {
        column["name"] for column in sa.inspect(connection).get_columns("organization_users")
    }
