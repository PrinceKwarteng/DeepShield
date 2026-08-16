"""Generate additive, fake-positive validation evidence without fitting models."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from preprocessing.audio_features import FEATURE_SCHEMA_VERSION
from training.compare_models import evaluate_model_details
from training.train_asvspoof2019_la import load_cached

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_ROOT = BASE_DIR / "dataset" / "manifests" / "feature_cache" / FEATURE_SCHEMA_VERSION
REPORT_DIR = BASE_DIR / "model" / "reports" / "corrected_validation"
CANDIDATES = {
    "SVM": BASE_DIR / "model" / "candidates" / "asvspoof2019_la_svm.joblib",
    "Random Forest": BASE_DIR / "model" / "candidates" / "asvspoof2019_la_random_forest.joblib",
}
ORIGINAL_REPORTS = (
    BASE_DIR / "model" / "reports" / "asvspoof2019_la_validation_report.json",
    BASE_DIR / "model" / "reports" / "asvspoof2019_la_validation_metrics.csv",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plot_confusion(matrix: np.ndarray, model_name: str, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks((0, 1), ("Predicted Real", "Predicted Fake"))
    axis.set_yticks((0, 1), ("Actual Real", "Actual Fake"))
    axis.set_title(f"{model_name} Corrected Confusion Matrix\nPositive class = FAKE / SPOOF")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(int(matrix[row, column])), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_roc(binary_labels: np.ndarray, probabilities: np.ndarray, model_name: str, auc: str, output: Path) -> None:
    false_positive_rate, true_positive_rate, _ = roc_curve(binary_labels, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(false_positive_rate, true_positive_rate, label=f"{model_name} (AUC={auc})")
    axis.plot((0, 1), (0, 1), linestyle="--", color="gray", label="Chance")
    axis.set(xlabel="False Positive Rate (REAL classified FAKE)", ylabel="True Positive Rate (FAKE recall)", title=f"{model_name} Corrected ROC\nPositive class = FAKE / SPOOF")
    axis.legend(loc="lower right")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_precision_recall(binary_labels: np.ndarray, probabilities: np.ndarray, model_name: str, average_precision: str, output: Path) -> None:
    precision, recall, _ = precision_recall_curve(binary_labels, probabilities)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(recall, precision, label=f"{model_name} (AP={average_precision})")
    axis.set(xlabel="Recall for FAKE / SPOOF", ylabel="Precision for FAKE / SPOOF", title=f"{model_name} Precision-Recall\nPositive class = FAKE / SPOOF")
    axis.legend(loc="lower left")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def numeric_metrics(row: dict[str, str]) -> dict:
    integer_keys = {"Real_Support", "Fake_Support", "TN", "FP", "FN", "TP", "Fake_False_Negatives", "Real_False_Positives", "Positive_Probability_Column"}
    text_keys = {"Model", "Positive_Class", "Negative_Class", "Probability_Class_Order"}
    result = {}
    for key, value in row.items():
        if key in text_keys:
            result[key] = value
        elif key in integer_keys:
            result[key] = int(value)
        else:
            result[key] = float(value)
    return result


def comparison_markdown(rows: list[dict[str, str]]) -> str:
    by_model = {row["Model"]: row for row in rows}
    metrics = (
        ("Accuracy", "Accuracy"), ("Macro precision", "Macro_Precision"), ("Macro recall", "Macro_Recall"),
        ("Macro F1", "Macro_F1"), ("Weighted precision", "Weighted_Precision"),
        ("Weighted recall", "Weighted_Recall"), ("Weighted F1", "Weighted_F1"),
        ("ROC-AUC", "ROC_AUC"), ("Average Precision", "Average_Precision"),
        ("Real precision", "Real_Precision"), ("Real recall", "Real_Recall"), ("Real F1", "Real_F1"),
        ("Fake precision", "Fake_Precision"), ("Fake recall", "Fake_Recall"), ("Fake F1", "Fake_F1"),
        ("TN", "TN"), ("FP", "FP"), ("FN", "FN"), ("TP", "TP"),
        ("Fake false-negative rate", "Fake_False_Negative_Rate"),
        ("Real false-positive rate", "Real_False_Positive_Rate"),
        ("Validation inference/evaluation seconds", "Validation_Inference_Seconds"),
        ("Training time", "Training_Time"), ("Artifact bytes", "Artifact_Size_Bytes"),
        ("Artifact SHA-256", "Artifact_SHA256"),
    )
    lines = [
        "# Corrected ASVspoof 2019 LA Development Validation", "",
        "**Positive class:** FAKE / SPOOF", "", "**Negative class:** REAL / BONA-FIDE", "",
        "The original validation evidence is preserved. This additive package corrects semantic class orientation; it is not an independent external test and does not authorize deployment.", "",
        "| Metric | SVM | Random Forest |", "|---|---:|---:|",
    ]
    for label, key in metrics:
        lines.append(f"| {label} | {by_model['SVM'][key]} | {by_model['Random Forest'][key]} |")
    lines.extend([
        "", "## Security and business interpretation", "",
        "Random Forest has the lower fake false-negative count and therefore the higher spoof recall. However, it flags substantially more real audio as fake, creating much greater legitimate-user friction and operational review burden.", "",
        "SVM retains high spoof recall while providing materially better real recall, macro F1, and overall error balance. Considering both fraud acceptance risk and legitimate-customer burden, **RECOMMENDED FOR PRODUCTION REVIEW: SVM**.", "",
        "This recommendation is not deployment authorization. Thresholds were not tuned and neither candidate was modified or refitted.", "",
        "**VALIDATION BASIS:** ASVspoof 2019 LA DEVELOPMENT", "",
        "**INDEPENDENT EXTERNAL TEST:** NOT YET PERFORMED", "",
        "**PRODUCTION MODEL:** NOT YET DEPLOYED", "",
    ])
    return "\n".join(lines)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    features, semantic_labels = load_cached(CACHE_ROOT, "validation")
    if features.shape != (24_844, 424):
        raise RuntimeError(f"Expected validation shape (24844, 424), got {features.shape}.")
    class_counts = {label: int(np.sum(semantic_labels == label)) for label in ("real", "fake")}
    if class_counts != {"real": 2_548, "fake": 22_296}:
        raise RuntimeError(f"Unexpected validation class counts: {class_counts}.")

    rows: list[dict[str, str]] = []
    models: dict[str, dict] = {}
    for model_name, artifact_path in CANDIDATES.items():
        checksum_before = sha256_file(artifact_path)
        model = joblib.load(artifact_path)
        metadata = getattr(model, "deepshield_metadata", {}) or {}
        if metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION or metadata.get("feature_count") != 424:
            raise RuntimeError(f"{model_name} metadata is incompatible with the canonical 424-feature schema.")

        started = perf_counter()
        details = evaluate_model_details(model_name, model, features, semantic_labels, positive_label="fake")
        elapsed = perf_counter() - started
        checksum_after = sha256_file(artifact_path)
        if checksum_after != checksum_before:
            raise RuntimeError(f"Candidate artifact changed during evaluation: {artifact_path}.")

        row = dict(details.metrics)
        row.update({
            "Validation_Inference_Seconds": f"{elapsed:.6f}",
            "Training_Time": "NOT AVAILABLE",
            "Artifact_Size_Bytes": str(artifact_path.stat().st_size),
            "Artifact_SHA256": checksum_after,
        })
        rows.append(row)
        slug = "svm" if model_name == "SVM" else "random_forest"
        plot_confusion(details.confusion_matrix, model_name, REPORT_DIR / f"{slug}_corrected_confusion_matrix.png")
        plot_roc(details.binary_labels, details.positive_probabilities, model_name, row["ROC_AUC"], REPORT_DIR / f"{slug}_corrected_roc_curve.png")
        plot_precision_recall(details.binary_labels, details.positive_probabilities, model_name, row["Average_Precision"], REPORT_DIR / f"{slug}_precision_recall_curve.png")

        encoded_order = list(details.positive_class.probability_class_order)
        semantic_order = model.label_encoder.inverse_transform(np.asarray(encoded_order)).tolist()
        models[model_name] = {
            "artifact": {
                "path": str(artifact_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "size_bytes": artifact_path.stat().st_size,
                "sha256": checksum_after,
                "model_type": metadata.get("model_type"),
                "model_version": metadata.get("model_version"),
                "feature_schema": metadata.get("feature_schema_version"),
                "feature_count": metadata.get("feature_count"),
                "encoded_class_order": encoded_order,
                "semantic_class_order": semantic_order,
                "positive_probability_column": details.positive_class.probability_column,
                "dataset_version": metadata.get("dataset_version"),
                "random_seed": metadata.get("random_seed"),
            },
            "metrics": numeric_metrics(details.metrics),
            "confusion_matrix": {
                "orientation": [["TN", "FP"], ["FN", "TP"]],
                "labels": ["real", "fake"],
                "values": details.confusion_matrix.tolist(),
            },
            "timing": {
                "validation_inference_and_evaluation_seconds": elapsed,
                "method": "Wall-clock evaluate_model_details over all 24,844 development vectors; includes predict_proba, predict, and metric aggregation.",
                "training_seconds": None,
                "training_time_status": "NOT AVAILABLE",
            },
        }

    with (REPORT_DIR / "corrected_validation_metrics.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    original_evidence = []
    for path in ORIGINAL_REPORTS:
        original_evidence.append({"path": str(path.relative_to(BASE_DIR)).replace("\\", "/"), "sha256": sha256_file(path), "preserved": True})
    report = {
        "report_version": "corrected-validation-v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "validation_basis": "ASVspoof 2019 LA DEVELOPMENT",
        "independent_external_test": "NOT YET PERFORMED",
        "production_model": "NOT YET DEPLOYED",
        "positive_class": "fake / spoof / deepfake",
        "negative_class": "real / bona-fide",
        "binary_target": {"fake": 1, "real": 0},
        "validation_data": {"feature_cache": str(CACHE_ROOT.relative_to(BASE_DIR)).replace("\\", "/"), "feature_schema": FEATURE_SCHEMA_VERSION, "feature_count": features.shape[1], "samples": features.shape[0], "class_counts": class_counts},
        "original_evidence": original_evidence,
        "defect_corrected": "The original evaluator selected P(fake) but passed encoded labels where class 1 meant real to ROC-AUC, and interpreted confusion cells without semantic orientation.",
        "models": models,
        "recommendation": "RECOMMENDED FOR PRODUCTION REVIEW: SVM",
        "recommendation_is_deployment_authorization": False,
        "limitations": ["Development validation is not an independent external test.", "Training time was not recoverable from logs or metadata.", "Default fitted decision behavior was evaluated; thresholds were not tuned.", "Validation timing includes minor metric aggregation overhead."],
    }
    (REPORT_DIR / "corrected_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORT_DIR / "CORRECTED_VALIDATION_REPORT.md").write_text(comparison_markdown(rows), encoding="utf-8")
    print(json.dumps({"output": str(REPORT_DIR), "models": {row["Model"]: row for row in rows}}, indent=2))


if __name__ == "__main__":
    main()
