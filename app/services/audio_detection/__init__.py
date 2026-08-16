from dataclasses import dataclass
from pathlib import Path

from preprocessing.audio_cleaning import PREPROCESSING_CONFIG
from preprocessing.audio_features import FEATURE_SCHEMA_VERSION

from app.services.deepfake_detector import DeepfakeDetector


@dataclass(frozen=True)
class AudioAnalysisResult:
    available: bool
    status: str
    classification: str | None
    confidence: float | None
    model_version: str | None
    model_id: str | None
    feature_schema: str
    preprocessing: dict
    processed_audio_path: Path | None = None

    def to_module_dict(self) -> dict:
        return {
            "available": self.available,
            "status": self.status,
            "classification": self.classification,
            "outcome": self.classification,
            "confidence": self.confidence,
            "model_version": self.model_version,
            "model_id": self.model_id,
            "feature_schema": self.feature_schema,
            "preprocessing_version": self.feature_schema,
        }


class AudioDetectionService:
    """Shared adapter around the canonical research detector and feature pipeline."""

    def __init__(self, model_path: str | Path, processed_upload_folder: str | Path) -> None:
        self.detector = DeepfakeDetector(model_path, processed_upload_folder)

    def analyze(self, audio_path: str | Path) -> AudioAnalysisResult:
        prediction = self.detector.predict(audio_path)
        metadata = getattr(self.detector._model, "deepshield_metadata", {}) or {}
        if not prediction.model_loaded:
            return AudioAnalysisResult(
                available=False,
                status="MODEL_NOT_AVAILABLE",
                classification=None,
                confidence=None,
                model_version=None,
                model_id=None,
                feature_schema=FEATURE_SCHEMA_VERSION,
                preprocessing=dict(PREPROCESSING_CONFIG),
            )
        return AudioAnalysisResult(
            available=True,
            status="COMPLETED",
            classification=prediction.label,
            confidence=prediction.confidence,
            model_version=metadata.get("model_version"),
            model_id=metadata.get("model_id"),
            feature_schema=metadata.get("feature_schema_version", FEATURE_SCHEMA_VERSION),
            preprocessing=metadata.get("preprocessing", dict(PREPROCESSING_CONFIG)),
            processed_audio_path=prediction.processed_audio_path,
        )
