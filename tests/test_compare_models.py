import numpy as np

from training.compare_models import (
    build_feature_group_importance,
    compare_models,
    infer_feature_group,
    save_metrics_table,
)


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    real_features = np.tile(np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32), (12, 1))
    fake_features = np.tile(np.array([1.1, 1.2, 1.3, 1.4], dtype=np.float32), (12, 1))
    features = np.vstack([real_features, fake_features])
    labels = np.array(["real"] * 12 + ["fake"] * 12)
    return features, labels


def test_compare_models_returns_metric_and_importance_tables():
    features, labels = make_dataset()
    feature_names = [
        "mfcc_0_mean",
        "delta_mfcc_0_mean",
        "spectral_centroid_0_mean",
        "mel_spectrogram_0_mean",
    ]

    comparison = compare_models(
        features=features,
        labels=labels,
        feature_names=feature_names,
        test_size=0.25,
        random_state=42,
        n_estimators=20,
    )

    assert len(comparison["metrics"]) == 2
    assert comparison["metrics"][0]["Model"] == "SVM"
    assert comparison["metrics"][1]["Model"] == "Random Forest"
    assert comparison["confusion_matrices"]["SVM"].shape == (2, 2)
    assert comparison["confusion_matrices"]["Random Forest"].shape == (2, 2)
    assert len(comparison["feature_importance"]) == features.shape[1]
    assert comparison["feature_group_importance"]


def test_feature_group_importance_aggregates_known_groups():
    rows = [
        {"Feature": "mfcc_0_mean", "Importance": "0.30000000"},
        {"Feature": "mfcc_1_std", "Importance": "0.20000000"},
        {"Feature": "spectral_rolloff_0_mean", "Importance": "0.10000000"},
    ]

    grouped = build_feature_group_importance(rows)

    assert grouped[0]["Feature Group"] == "mfcc"
    assert grouped[0]["Total Importance"] == "0.50000000"
    assert infer_feature_group("zero_crossing_rate_0_mean") == "zero_crossing_rate"


def test_save_metrics_table_writes_csv(tmp_path):
    output_path = tmp_path / "metrics.csv"
    rows = [{"Model": "SVM", "Accuracy": "1.0000"}]

    saved_path = save_metrics_table(rows, output_path)

    assert saved_path.exists()
    assert "Accuracy" in saved_path.read_text(encoding="utf-8")
