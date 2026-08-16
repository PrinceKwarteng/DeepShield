import pytest
from sqlalchemy.exc import IntegrityError

from app.extensions import db
from app.models import ApiCredential, CommercialDetection, Organization, RiskAssessment


def create_organization(name, slug, *, is_active=True):
    organization = Organization(name=name, slug=slug, is_active=is_active)
    db.session.add(organization)
    db.session.flush()
    return organization


def create_credential(organization_id, name, raw_key, *, is_active=True):
    credential = ApiCredential(
        organization_id=organization_id,
        name=name,
        key_prefix=raw_key[:12],
        key_hash=ApiCredential.hash_key(raw_key),
        is_active=is_active,
    )
    db.session.add(credential)
    return credential


def create_detection(organization_id, scan_id):
    detection = CommercialDetection(
        scan_id=scan_id,
        organization_id=organization_id,
        media_type="audio",
        status="ANALYZED",
    )
    db.session.add(detection)
    db.session.flush()
    db.session.add(
        RiskAssessment(
            detection_id=detection.id,
            level="low",
            score=0.1,
            status="ASSESSED",
            strategy_version="test-v1",
        )
    )
    return detection


def test_inactive_organization_credential_is_rejected(app, client):
    raw_key = "ds_inactive_org_key"

    with app.app_context():
        organization = create_organization("Inactive Tenant", "inactive-tenant", is_active=False)
        credential = create_credential(organization.id, "Inactive tenant key", raw_key)
        db.session.commit()
        credential_id = credential.id

    response = client.get("/api/v1/detections", headers={"X-API-Key": raw_key})

    assert response.status_code == 401
    assert response.get_json() == {"error": "UNAUTHORIZED"}
    with app.app_context():
        assert db.session.get(ApiCredential, credential_id).last_used_at is None


def test_missing_organization_credential_is_rejected_by_database(app):
    raw_key = "ds_missing_org_key"

    with app.app_context():
        create_credential(999_999, "Orphan key", raw_key)
        with pytest.raises(IntegrityError):
            db.session.commit()
        db.session.rollback()


def test_revoked_credential_is_rejected(app, client):
    raw_key = "ds_revoked_key"

    with app.app_context():
        organization = create_organization("Active Tenant", "active-tenant")
        credential = create_credential(
            organization.id,
            "Revoked key",
            raw_key,
            is_active=False,
        )
        db.session.commit()
        credential_id = credential.id

    response = client.get("/api/v1/detections", headers={"X-API-Key": raw_key})

    assert response.status_code == 401
    assert response.get_json() == {"error": "UNAUTHORIZED"}
    with app.app_context():
        assert db.session.get(ApiCredential, credential_id).last_used_at is None


def test_matching_credential_is_found_when_prefixes_collide(app, client):
    shared_prefix = "ds_collision"
    decoy_key = shared_prefix + "A" * 32
    valid_key = shared_prefix + "B" * 32

    with app.app_context():
        organization = create_organization("Collision Tenant", "collision-tenant")
        decoy = create_credential(organization.id, "Decoy", decoy_key)
        valid = create_credential(organization.id, "Valid", valid_key)
        db.session.commit()
        decoy_id = decoy.id
        valid_id = valid.id

    response = client.get("/api/v1/detections", headers={"X-API-Key": valid_key})

    assert response.status_code == 200
    assert response.get_json() == {"items": []}
    with app.app_context():
        assert db.session.get(ApiCredential, decoy_id).last_used_at is None
        assert db.session.get(ApiCredential, valid_id).last_used_at is not None


def test_detection_list_and_detail_are_tenant_scoped(app, client):
    alpha_key = "ds_alpha_tenant_key"
    beta_key = "ds_beta_tenant_key"

    with app.app_context():
        alpha = create_organization("Alpha", "alpha")
        beta = create_organization("Beta", "beta")
        create_credential(alpha.id, "Alpha key", alpha_key)
        create_credential(beta.id, "Beta key", beta_key)
        create_detection(alpha.id, "alpha-scan")
        create_detection(beta.id, "beta-scan")
        db.session.commit()

    alpha_headers = {"X-API-Key": alpha_key}
    beta_headers = {"X-API-Key": beta_key}

    alpha_list = client.get("/api/v1/detections", headers=alpha_headers)
    beta_list = client.get("/api/v1/detections", headers=beta_headers)

    assert alpha_list.status_code == 200
    assert [item["scan_id"] for item in alpha_list.get_json()["items"]] == ["alpha-scan"]
    assert beta_list.status_code == 200
    assert [item["scan_id"] for item in beta_list.get_json()["items"]] == ["beta-scan"]

    assert client.get("/api/v1/detections/alpha-scan", headers=alpha_headers).status_code == 200
    assert client.get("/api/v1/detections/alpha-scan", headers=beta_headers).status_code == 404
    assert client.get("/api/v1/detections/beta-scan", headers=beta_headers).status_code == 200
    assert client.get("/api/v1/detections/beta-scan", headers=alpha_headers).status_code == 404
