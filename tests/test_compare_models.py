import numpy as np
from sklearn.preprocessing import LabelEncoder

from training.compare_models import (
    build_feature_group_importance,
    compare_models,
    evaluate_model,
    evaluate_model_details,
    infer_feature_group,
    resolve_semantic_class,
    semantic_class_probabilities,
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


class ReversedProbabilityOrderModel:
    """Small deterministic model whose probability columns are [real, fake]."""

    def __init__(self):
        self.label_encoder = LabelEncoder().fit(["fake", "real"])
        self.classes_ = np.array([1, 0])

    def predict(self, features):
        return np.array([1, 0, 0, 1, 0])

    def predict_proba(self, features):
        # Column 0 is P(real); column 1 is P(fake).
        return np.array(
            [
                [0.9, 0.1],
                [0.8, 0.2],
                [0.7, 0.3],
                [0.2, 0.8],
                [0.1, 0.9],
            ]
        )


class ExplicitOrderEncoder:
    """Minimal encoder proving evaluation does not depend on alphabetical encoding."""

    def __init__(self):
        self.classes_ = np.array(["real", "fake"])

    def transform(self, labels):
        mapping = {label: index for index, label in enumerate(self.classes_)}
        return np.array([mapping[label] for label in labels])

    def inverse_transform(self, labels):
        return np.array([self.classes_[int(label)] for label in labels])


class ReversedEncoderOrderModel(ReversedProbabilityOrderModel):
    def __init__(self):
        self.label_encoder = ExplicitOrderEncoder()
        self.classes_ = np.array([0, 1])

    def predict(self, features):
        return np.array([0, 1, 1, 0, 1])


def test_semantic_fake_resolution_uses_encoder_and_fitted_probability_order():
    model = ReversedProbabilityOrderModel()

    resolution = resolve_semantic_class(model, "fake")
    probabilities, probability_resolution = semantic_class_probabilities(
        model,
        np.zeros((5, 1)),
        "fake",
    )

    assert model.label_encoder.classes_.tolist() == ["fake", "real"]
    assert resolution.semantic_label == "fake"
    assert resolution.encoded_label == 0
    assert resolution.probability_class_order == (1, 0)
    assert resolution.probability_column == 1
    assert probability_resolution == resolution
    np.testing.assert_allclose(probabilities, [0.1, 0.2, 0.3, 0.8, 0.9])


def test_evaluation_orients_probability_metrics_and_confusion_cells_to_fake():
    model = ReversedProbabilityOrderModel()
    # Encoded through classes [fake, real]: three real samples, then two fake samples.
    labels = model.label_encoder.transform(["real", "real", "real", "fake", "fake"])

    details = evaluate_model_details("reversed-order", model, np.zeros((5, 1)), labels, "fake")
    row, matrix = details.metrics, details.confusion_matrix

    # P(fake) perfectly ranks fake over real even though fake is encoded 0 and
    # occupies probability column 1. Using class 1 or column 0 would yield 0.0.
    assert row["ROC_AUC"] == "1.0000"
    assert row["Average_Precision"] == "1.0000"
    assert row["Positive_Class"] == "fake"
    assert row["Negative_Class"] == "real"
    assert row["Positive_Probability_Column"] == "1"

    # Rows are actual [real, fake], columns are predicted [real, fake].
    np.testing.assert_array_equal(matrix, np.array([[1, 2], [1, 1]]))
    assert row["TN"] == "1"
    assert row["FP"] == "2"
    assert row["FN"] == "1"
    assert row["TP"] == "1"
    assert row["Fake_False_Negatives"] == "1"
    assert row["Fake_False_Negative_Rate"] == "0.5000"
    assert row["Real_False_Positives"] == "2"
    assert row["Real_False_Positive_Rate"] == "0.6667"
    assert row["Fake_Recall"] == "0.5000"
    assert row["Real_Recall"] == "0.3333"
    np.testing.assert_array_equal(details.binary_labels, [0, 0, 0, 1, 1])
    np.testing.assert_allclose(details.positive_probabilities, [0.1, 0.2, 0.3, 0.8, 0.9])
    assert details.positive_class.semantic_label == "fake"
    assert details.negative_class.semantic_label == "real"


def test_encoded_positive_argument_remains_compatible_without_reversing_orientation():
    model = ReversedProbabilityOrderModel()
    labels = model.label_encoder.transform(["real", "real", "real", "fake", "fake"])

    semantic_row, semantic_matrix = evaluate_model("semantic", model, np.zeros((5, 1)), labels, "fake")
    encoded_row, encoded_matrix = evaluate_model("encoded", model, np.zeros((5, 1)), labels, 0)

    assert encoded_row["Positive_Class"] == "fake"
    assert encoded_row["ROC_AUC"] == semantic_row["ROC_AUC"]
    assert encoded_row["Average_Precision"] == semantic_row["Average_Precision"]
    np.testing.assert_array_equal(encoded_matrix, semantic_matrix)


def test_future_encoder_class_order_change_keeps_fake_as_positive():
    model = ReversedEncoderOrderModel()
    labels = model.label_encoder.transform(["real", "real", "real", "fake", "fake"])

    row, matrix = evaluate_model("alternate-encoder", model, np.zeros((5, 1)), labels)

    assert resolve_semantic_class(model, "fake").encoded_label == 1
    assert row["Positive_Class"] == "fake"
    assert row["ROC_AUC"] == "1.0000"
    assert row["Average_Precision"] == "1.0000"
    np.testing.assert_array_equal(matrix, np.array([[1, 2], [1, 1]]))
