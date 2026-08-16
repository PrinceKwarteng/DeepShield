from io import BytesIO

import joblib
import numpy as np
import soundfile as sf

from app.models import DetectionResult


class UploadWorkflowModel:
    classes_ = np.array(["real", "deepfake"])

    def predict_proba(self, features):
        return np.array([[0.1, 0.9]])


def make_wav_bytes() -> BytesIO:
    sample_rate = 16_000
    times = np.linspace(0, 1.0, sample_rate, endpoint=False)
    audio = (0.25 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
    buffer = BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV")
    buffer.seek(0)
    return buffer


def test_upload_audio_runs_prediction_and_records_result(app, client, tmp_path):
    model_path = tmp_path / "test_detector.joblib"
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    joblib.dump(UploadWorkflowModel(), model_path)

    app.config["MODEL_PATH"] = model_path
    app.config["UPLOAD_FOLDER"] = upload_dir
    app.config["PROCESSED_UPLOAD_FOLDER"] = processed_dir

    response = client.post(
        "/detect/",
        data={"audio_file": (make_wav_bytes(), "sample.wav")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert b"Deepfake" in response.data
    assert b"90.00%" in response.data

    with app.app_context():
        result = DetectionResult.query.one()
        assert result.prediction == "deepfake"
        assert result.confidence == 0.9

    assert any(upload_dir.glob("*.wav"))
    assert any(processed_dir.glob("*.wav"))
