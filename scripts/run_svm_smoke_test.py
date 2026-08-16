"""Run a clearly non-production SVM smoke test on processed training WAVs only."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np

from preprocessing.audio_features import FEATURE_SCHEMA_VERSION, extract_detection_features, get_feature_schema_names
from training.train_svm import print_evaluation, save_model, train_and_evaluate_svm

BASE_DIR = Path(__file__).resolve().parent.parent


def select_paths(root: Path, per_class: int, random_state: int) -> tuple[dict[str, list[Path]], dict[str, int]]:
    """Snapshot a deterministic, balanced development-only subset of train WAVs."""
    rng = np.random.default_rng(random_state)
    available = {label: sorted((root / label).glob("*.wav")) for label in ("real", "fake")}
    selected = {}
    for label, paths in available.items():
        if len(paths) < per_class:
            raise RuntimeError(f"Need {per_class} processed train/{label} WAVs; found {len(paths)}")
        indices = np.sort(rng.choice(len(paths), size=per_class, replace=False))
        selected[label] = [paths[index] for index in indices]
    return selected, {label: len(paths) for label, paths in available.items()}


def run_smoke_test(train_root: Path, model_path: Path, metadata_path: Path, per_class: int = 50, random_state: int = 42) -> dict:
    selected, available = select_paths(train_root, per_class, random_state)
    features, labels, failures = [], [], []
    for label in ("real", "fake"):
        for path in selected[label]:
            try:
                vector = extract_detection_features(path)
                if vector.size != 424 or not np.isfinite(vector).all():
                    raise ValueError(f"invalid feature vector: length={vector.size}, finite={np.isfinite(vector).all()}")
                features.append(vector); labels.append(label)
            except Exception as error:
                failures.append({"path": str(path), "error": f"{type(error).__name__}: {error}"})
    if failures:
        raise RuntimeError(f"Feature extraction failed for {len(failures)} selected files: {failures[:3]}")
    x, y = np.vstack(features).astype(np.float32), np.asarray(labels)
    model, evaluation = train_and_evaluate_svm(x, y, test_size=0.2, random_state=random_state)
    save_model(model, model_path)
    loaded = joblib.load(model_path)
    sample_features = x[:1]
    probabilities = loaded.predict_proba(sample_features)[0]
    raw_prediction = loaded.predict(sample_features)[0]
    classes = loaded.label_encoder.inverse_transform(loaded.named_steps["classifier"].classes_).tolist()
    metadata = {
        "development_only": True,
        "partial_dataset": True,
        "valid_for_final_research": False,
        "warning": "PARTIAL-DATASET DEVELOPMENT METRICS — NOT FINAL",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_path": str(model_path),
        "training_source": "dataset/processed/train only; no validation files used",
        "available_training_counts": available,
        "selected_stratified_subset": {"per_class": per_class, "total": int(y.size), "random_state": random_state},
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_count": int(x.shape[1]),
        "feature_failures": failures,
        "svm_configuration": {"random_state": random_state, "class_weight": "balanced", "probability_calibration": "CalibratedClassifierCV(cv=3, method=sigmoid)"},
        "internal_development_metrics_not_final": {"accuracy": evaluation.accuracy, "precision": evaluation.precision, "recall": evaluation.recall, "f1": evaluation.f1, "roc_auc": evaluation.roc_auc, "confusion_matrix": evaluation.confusion_matrix.tolist()},
        "reload_check": {"model_loads": True, "predict_proba": True, "probability_count": len(probabilities), "classes": classes, "predicted_label": loaded.label_encoder.inverse_transform([raw_prediction])[0]},
        "flask_structural_compatibility": bool(hasattr(loaded, "predict") and hasattr(loaded, "predict_proba") and hasattr(loaded, "label_encoder") and x.shape[1] == len(get_feature_schema_names())),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("PARTIAL-DATASET DEVELOPMENT METRICS — NOT FINAL")
    print_evaluation(evaluation)
    print(json.dumps({"available_training_counts": available, "selected": int(y.size), "feature_failures": len(failures), "model_path": str(model_path), "metadata_path": str(metadata_path), "flask_structural_compatibility": metadata["flask_structural_compatibility"]}, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, default=BASE_DIR / "dataset" / "processed" / "train")
    parser.add_argument("--model-path", type=Path, default=BASE_DIR / "model" / "experimental" / "svm_smoke_test.joblib")
    parser.add_argument("--metadata-path", type=Path, default=BASE_DIR / "model" / "experimental" / "svm_smoke_test_metadata.json")
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    run_smoke_test(args.train_root, args.model_path, args.metadata_path, args.per_class, args.random_state)


if __name__ == "__main__": main()
