from io import BytesIO

import pytest

from app import create_app
from app.config import ProductionConfig


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_index_page_loads(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"DeepShield" in response.data


def test_html_errors_are_consistent_and_do_not_expose_diagnostics(client):
    response = client.get("/not-a-real-page")

    assert response.status_code == 404
    assert b"Page not found" in response.data
    assert b"Traceback" not in response.data


def test_content_security_policy_allows_pinned_ui_assets(client):
    policy = client.get("/").headers["Content-Security-Policy"]

    assert "https://cdn.jsdelivr.net" in policy
    assert "object-src 'none'" in policy
    assert "form-action 'self'" in policy


def test_historical_commercial_entry_redirects_to_security_center(client):
    response = client.get("/commercial/")

    assert response.status_code == 308
    assert response.headers["Location"].endswith("/security-center/")


def test_production_rejects_the_default_session_secret(monkeypatch):
    monkeypatch.setattr(ProductionConfig, "SECRET_KEY", "dev-secret-key")

    with pytest.raises(RuntimeError, match="non-default SECRET_KEY"):
        create_app("production")


def test_unknown_configuration_profile_fails_closed():
    with pytest.raises(ValueError, match="Unknown Flask configuration profile"):
        create_app("prod-typo")


def test_detection_requires_audio_file(client):
    response = client.post("/detect/", data={}, follow_redirects=True)

    assert response.status_code == 200
    assert b"Please select an audio file." in response.data


def test_detection_rejects_unsupported_file(client):
    response = client.post(
        "/detect/",
        data={"audio_file": (BytesIO(b"not audio"), "sample.txt")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )

    assert response.status_code == 200
    assert b"Unsupported file type. Upload a WAV audio file." in response.data
