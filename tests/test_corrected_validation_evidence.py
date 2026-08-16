import json
from pathlib import Path


REPORT_DIR = Path(__file__).resolve().parent.parent / "model" / "reports" / "corrected_validation"


def load_report():
    return json.loads((REPORT_DIR / "corrected_validation_report.json").read_text(encoding="utf-8"))


def test_corrected_evidence_declares_semantic_orientation_and_matrix_mapping():
    report = load_report()

    assert report["validation_basis"] == "ASVspoof 2019 LA DEVELOPMENT"
    assert report["positive_class"] == "fake / spoof / deepfake"
    assert report["binary_target"] == {"fake": 1, "real": 0}
    assert report["independent_external_test"] == "NOT YET PERFORMED"
    assert report["production_model"] == "NOT YET DEPLOYED"
    for model in report["models"].values():
        matrix = model["confusion_matrix"]
        metrics = model["metrics"]
        assert matrix["orientation"] == [["TN", "FP"], ["FN", "TP"]]
        assert matrix["labels"] == ["real", "fake"]
        assert matrix["values"] == [[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]]
        assert metrics["Positive_Class"] == "fake"
        assert model["artifact"]["feature_schema"] == "deepshield-classical-v1"
        assert model["artifact"]["feature_count"] == 424


def test_corrected_package_is_additive_complete_and_not_deployment_authorization():
    report = load_report()
    expected_figures = {
        "svm_corrected_confusion_matrix.png",
        "svm_corrected_roc_curve.png",
        "svm_precision_recall_curve.png",
        "random_forest_corrected_confusion_matrix.png",
        "random_forest_corrected_roc_curve.png",
        "random_forest_precision_recall_curve.png",
    }

    assert report["recommendation"] == "RECOMMENDED FOR PRODUCTION REVIEW: SVM"
    assert report["recommendation_is_deployment_authorization"] is False
    assert all(item["preserved"] for item in report["original_evidence"])
    assert all("corrected_validation" not in item["path"] for item in report["original_evidence"])
    for filename in expected_figures:
        assert (REPORT_DIR / filename).stat().st_size > 0
