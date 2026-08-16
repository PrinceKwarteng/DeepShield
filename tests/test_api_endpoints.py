def test_public_pages_load(client):
    endpoints = ["/", "/detect/", "/about", "/contact", "/health"]

    for endpoint in endpoints:
        response = client.get(endpoint)

        assert response.status_code == 200


def test_health_endpoint_returns_service_payload(client):
    response = client.get("/health")

    assert response.get_json() == {"service": "DeepShield", "status": "ok"}
