"""Metadata attached to joblib model pipelines for reproducible inference."""
from datetime import UTC, datetime
import platform
from importlib.metadata import version

from preprocessing.audio_cleaning import PREPROCESSING_CONFIG
from preprocessing.audio_features import FEATURE_SCHEMA_VERSION


def attach_model_metadata(model, *, model_type: str, random_seed: int, feature_names: list[str], dataset_version: str = "unversioned") -> None:
    model.deepshield_metadata = {
        "model_type": model_type,
        "model_version": "1.0",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "preprocessing": dict(PREPROCESSING_CONFIG),
        "random_seed": random_seed,
        "dataset_version": dataset_version,
        "training_timestamp_utc": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "package_versions": {name: version(name) for name in ("numpy", "scikit-learn", "librosa", "joblib")},
    }
