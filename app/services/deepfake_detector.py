from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from preprocessing.audio_features import extract_audio_features
from preprocessing.audio_cleaning import preprocess_detection_file
from preprocessing.labels import normalize_prediction_label


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    model_loaded: bool
    processed_audio_path: Path | None = None


class DeepfakeDetector:
    def __init__(
        self,
        model_path: str | Path,
        processed_upload_folder: str | Path,
    ) -> None:
        self.model_path = Path(model_path)
        self.processed_upload_folder = Path(processed_upload_folder)
        self._model = self._load_model()

    def predict(self, audio_path: str | Path) -> PredictionResult:
        """Preprocess uploaded audio, extract features, and predict its class."""
        if self._model is None:
            return PredictionResult(
                label="needs_training",
                confidence=0.0,
                model_loaded=False,
            )

        processed_path = self._preprocess_upload(Path(audio_path))
        features = extract_audio_features(processed_path).reshape(1, -1)
        label, confidence = self._predict_features(features)

        return PredictionResult(
            label=label,
            confidence=confidence,
            model_loaded=True,
            processed_audio_path=processed_path,
        )

    def _load_model(self):
        if not self.model_path.exists():
            return None
        return joblib.load(self.model_path)

    def _preprocess_upload(self, audio_path: Path) -> Path:
        self.processed_upload_folder.mkdir(parents=True, exist_ok=True)
        processed_path = self.processed_upload_folder / audio_path.name
        return preprocess_detection_file(input_path=audio_path, output_path=processed_path)

    def _predict_features(self, features: np.ndarray) -> tuple[str, float]:
        if not hasattr(self._model, "predict_proba"):
            raw_label = self._model.predict(features)[0]
            return self._normalize_label(raw_label), 1.0

        probabilities = self._model.predict_proba(features)[0]
        class_labels = self._get_model_class_labels()
        predicted_index = int(np.argmax(probabilities))
        raw_label = class_labels[predicted_index]
        label = self._normalize_label(raw_label)
        confidence = float(probabilities[predicted_index])
        return label, confidence

    def _get_model_class_labels(self) -> list:
        classifier = getattr(self._model, "named_steps", {}).get("classifier")
        raw_classes = getattr(self._model, "classes_", None)
        if raw_classes is None and classifier is not None:
            raw_classes = getattr(classifier, "classes_", None)
        if raw_classes is None:
            raise RuntimeError("Model does not expose class labels.")

        label_encoder = getattr(self._model, "label_encoder", None)
        if label_encoder is not None:
            return label_encoder.inverse_transform(raw_classes).tolist()
        return list(raw_classes)

    @staticmethod
    def _normalize_label(label) -> str:
        return normalize_prediction_label(label)
