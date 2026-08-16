"""Protocol-safe ASVspoof 2019 LA candidate training.

This command intentionally has no test-set logic: official LA train is used
only for fitting and official LA development only for validation.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder

from preprocessing.audio_features import FEATURE_SCHEMA_VERSION, extract_detection_features, get_feature_schema_names
from training.compare_models import build_feature_group_importance, build_importance_rows, evaluate_model, save_importance_table, save_metrics_table
from training.model_metadata import attach_model_metadata
from training.train_random_forest import build_random_forest_pipeline, get_feature_importances
from training.train_svm import build_svm_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
STATUS_FIELDS = ["split", "label", "sample_id", "path", "status", "error"]


def samples(root: Path) -> list[tuple[str, str, Path]]:
    return [(split, label, path) for split in ("train", "validation") for label in ("real", "fake") for path in sorted((root / split / label).glob("*.wav"))]


def extract_one(path: Path) -> np.ndarray:
    vector = extract_detection_features(path)
    if vector.size != 424 or not np.isfinite(vector).all():
        raise ValueError(f"feature vector must be 424 finite values; got {vector.size}")
    return vector.astype(np.float32)


def cache_features(dataset_root: Path, cache_root: Path, status_path: Path, workers: int = 2) -> dict:
    """Extract every processed WAV once; valid .npy entries make this resumable."""
    entries = samples(dataset_root); status_path.parent.mkdir(parents=True, exist_ok=True); cache_root.mkdir(parents=True, exist_ok=True)
    pending, completed, failures = [], 0, []
    for split, label, path in entries:
        cache = cache_root / split / label / f"{path.stem}.npy"
        try:
            if cache.exists() and np.load(cache).shape == (424,): completed += 1; continue
        except Exception: cache.unlink(missing_ok=True)
        pending.append((split, label, path, cache))
    new_file = not status_path.exists()
    with status_path.open("a", encoding="utf-8", newline="") as status_file, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(status_file, fieldnames=STATUS_FIELDS)
        if new_file: writer.writeheader()
        futures = {pool.submit(extract_one, path): (split, label, path, cache) for split, label, path, cache in pending}
        for number, future in enumerate(as_completed(futures), 1):
            split, label, path, cache = futures[future]
            try:
                vector = future.result(); cache.parent.mkdir(parents=True, exist_ok=True); np.save(cache, vector)
                writer.writerow({"split": split, "label": label, "sample_id": path.stem, "path": str(path), "status": "ok", "error": ""}); completed += 1
            except Exception as error:
                message = f"{type(error).__name__}: {error}"; failures.append({"path": str(path), "error": message})
                writer.writerow({"split": split, "label": label, "sample_id": path.stem, "path": str(path), "status": "failed", "error": message})
            status_file.flush()
            if number % 100 == 0: print(f"Feature cache: {completed}/{len(entries)} complete; failures={len(failures)}", flush=True)
    if failures: raise RuntimeError(f"Feature extraction failed for {len(failures)} samples; training was not started.")
    if completed != len(entries): raise RuntimeError(f"Feature cache incomplete: {completed}/{len(entries)}")
    return {"total": len(entries), "completed": completed, "failures": failures}


def load_cached(cache_root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    vectors, labels = [], []
    for label in ("real", "fake"):
        for path in sorted((cache_root / split / label).glob("*.npy")):
            vectors.append(np.load(path)); labels.append(label)
    if not vectors or set(labels) != {"real", "fake"}: raise RuntimeError(f"Cached {split} data does not contain both classes")
    return np.vstack(vectors).astype(np.float32), np.asarray(labels)


def train_and_validate(cache_root: Path, model_dir: Path, report_dir: Path, random_state: int = 42, n_estimators: int = 300) -> dict:
    x_train, labels_train = load_cached(cache_root, "train"); x_validation, labels_validation = load_cached(cache_root, "validation")
    encoder = LabelEncoder(); y_train = encoder.fit_transform(labels_train); y_validation = encoder.transform(labels_validation); positive = int(np.where(encoder.classes_ == "fake")[0][0])
    candidates = {"SVM": build_svm_pipeline(random_state), "Random Forest": build_random_forest_pipeline(n_estimators, random_state)}
    model_dir.mkdir(parents=True, exist_ok=True); report_dir.mkdir(parents=True, exist_ok=True); rows, matrices = [], {}
    for name, model in candidates.items():
        model.fit(x_train, y_train); model.label_encoder = encoder; model.positive_label = "fake"
        attach_model_metadata(model, model_type=name.lower().replace(" ", "_"), random_seed=random_state, feature_names=get_feature_schema_names(), dataset_version="asvspoof2019_la_train_dev")
        row, matrix = evaluate_model(name, model, x_validation, y_validation, positive); rows.append(row); matrices[name] = matrix.tolist()
        joblib.dump(model, model_dir / ("asvspoof2019_la_svm.joblib" if name == "SVM" else "asvspoof2019_la_random_forest.joblib"))
    rf_importance = build_importance_rows(get_feature_schema_names(), get_feature_importances(candidates["Random Forest"]))
    save_metrics_table(rows, report_dir / "asvspoof2019_la_validation_metrics.csv"); save_importance_table(rf_importance, report_dir / "asvspoof2019_la_random_forest_feature_importance.csv")
    result = {"protocol": "official train fitted; official development validation only; no test split", "feature_schema_version": FEATURE_SCHEMA_VERSION, "train_samples": int(x_train.shape[0]), "validation_samples": int(x_validation.shape[0]), "validation_metrics": rows, "validation_confusion_matrices": matrices, "feature_group_importance": build_feature_group_importance(rf_importance), "created_at_utc": datetime.now(UTC).isoformat()}
    (report_dir / "asvspoof2019_la_validation_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SVM and Random Forest using official ASVspoof LA train/dev partitions.")
    parser.add_argument("--dataset", type=Path, default=BASE_DIR / "dataset" / "processed"); parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", type=Path, default=BASE_DIR / "dataset" / "manifests" / "feature_cache" / FEATURE_SCHEMA_VERSION)
    parser.add_argument("--model-dir", type=Path, default=BASE_DIR / "model" / "candidates"); parser.add_argument("--report-dir", type=Path, default=BASE_DIR / "model" / "reports")
    parser.add_argument("--random-state", type=int, default=42); parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args(); status = args.cache.parent / "asvspoof2019_la_feature_extraction_progress.csv"
    cache_features(args.dataset, args.cache, status, args.workers)
    report = train_and_validate(args.cache, args.model_dir, args.report_dir, args.random_state, args.n_estimators)
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
