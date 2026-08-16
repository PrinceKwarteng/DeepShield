import numpy as np
import joblib
import soundfile as sf
from sklearn.preprocessing import LabelEncoder

from app.services.deepfake_detector import DeepfakeDetector


class StringClassModel:
    classes_ = np.array(["real", "deepfake"])

    def predict_proba(self, features):
        return np.array([[0.2, 0.8]])


class EncodedClassModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        return np.array([[0.85, 0.15]])


def make_wav(path):
    sample_rate = 16_000
    times = np.linspace(0, 1.0, sample_rate, endpoint=False)
    audio = (0.25 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
    sf.write(path, audio, sample_rate)


def test_detector_preprocesses_extracts_features_and_predicts(tmp_path):
    audio_path = tmp_path / "upload.wav"
    processed_dir = tmp_path / "processed"
    make_wav(audio_path)

    detector = DeepfakeDetector(
        model_path=tmp_path / "missing.joblib",
        processed_upload_folder=processed_dir,
    )
    detector._model = StringClassModel()

    result = detector.predict(audio_path)

    assert result.model_loaded is True
    assert result.label == "deepfake"
    assert result.confidence == 0.8
    assert result.processed_audio_path == processed_dir / "upload.wav"
    assert result.processed_audio_path.exists()


def test_detector_decodes_label_encoded_models(tmp_path):
    detector = DeepfakeDetector(
        model_path=tmp_path / "missing.joblib",
        processed_upload_folder=tmp_path / "processed",
    )
    model = EncodedClassModel()
    encoder = LabelEncoder()
    encoder.fit(["deepfake", "real"])
    model.label_encoder = encoder
    detector._model = model

    label, confidence = detector._predict_features(np.zeros((1, 3), dtype=np.float32))

    assert label == "deepfake"
    assert confidence == 0.85


def test_detector_loads_joblib_model(tmp_path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(StringClassModel(), model_path)

    detector = DeepfakeDetector(
        model_path=model_path,
        processed_upload_folder=tmp_path / "processed",
    )

    assert detector._model is not None
    assert detector._get_model_class_labels() == ["real", "deepfake"]
