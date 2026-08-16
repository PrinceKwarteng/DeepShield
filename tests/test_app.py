from io import BytesIO


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_index_page_loads(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"DeepShield" in response.data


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
