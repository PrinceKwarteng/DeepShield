from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing.audio_features import extract_audio_features

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "deepfake_detector.joblib"


def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[str] = []

    for label in ("real", "deepfake"):
        label_dir = DATASET_DIR / label
        for audio_path in label_dir.glob("*"):
            if audio_path.is_file():
                features.append(extract_audio_features(audio_path))
                labels.append(label)

    if not features:
        raise RuntimeError("No audio files found in dataset/real or dataset/deepfake.")

    return np.vstack(features), np.array(labels)


def train() -> Path:
    x, y = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    print(classification_report(y_test, predictions))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return MODEL_PATH


if __name__ == "__main__":
    saved_path = train()
    print(f"Model saved to {saved_path}")
