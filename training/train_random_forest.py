import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from preprocessing.audio_features import get_audio_feature_vector_names
from training.train_svm import (
    DEFAULT_DATASET_DIR,
    SUPPORTED_AUDIO_EXTENSIONS,
    load_split_dataset,
    load_extracted_features,
    save_roc_curve_plot,
)
from training.model_metadata import attach_model_metadata
from preprocessing.audio_features import get_feature_schema_names

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "random_forest_deepfake_detector.joblib"
DEFAULT_ROC_PATH = BASE_DIR / "model" / "random_forest_roc_curve.png"


@dataclass(frozen=True)
class RandomForestEvaluation:
    """Container for Random Forest evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: np.ndarray
    roc_auc: float
    false_positive_rate: np.ndarray
    true_positive_rate: np.ndarray
    thresholds: np.ndarray


def main() -> None:
    """Train and evaluate the Random Forest classifier from CLI arguments."""
    args = parse_args()
    split_dataset = load_split_dataset(args.dataset)
    model, validation_evaluation, test_evaluation = train_validate_test_random_forest(
        split_dataset=split_dataset,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )
    print("Validation Metrics:")
    print_evaluation(validation_evaluation)
    print("Test Metrics:")
    print_evaluation(test_evaluation)
    save_model(model, args.model_path)
    save_roc_curve_plot(evaluation, args.roc_path)
    print_feature_importance(
        model,
        feature_names=load_feature_names(Path(args.dataset) / "train", split_dataset.x_train.shape[1]),
    )
    print(f"Model saved to: {Path(args.model_path).resolve()}")
    print(f"ROC curve saved to: {Path(args.roc_path).resolve()}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for Random Forest training."""
    parser = argparse.ArgumentParser(
        description="Train a Random Forest classifier for deepfake audio."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--roc-path", default=str(DEFAULT_ROC_PATH))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=300)
    return parser.parse_args()


def build_random_forest_pipeline(
    n_estimators: int = 300,
    random_state: int = 42,
) -> Pipeline:
    """Create the Random Forest model pipeline.

    Args:
        n_estimators: Number of decision trees in the forest.
        random_state: Random seed for reproducibility.

    Returns:
        A scikit-learn pipeline containing the Random Forest classifier.
    """
    return Pipeline(
        steps=[
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    random_state=random_state,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_and_evaluate_random_forest(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 300,
) -> tuple[Pipeline, RandomForestEvaluation]:
    """Split data, train a Random Forest classifier, and evaluate it.

    Args:
        features: Feature matrix with shape `(samples, features)`.
        labels: Label vector containing `real` and `fake`.
        test_size: Fraction of samples reserved for testing.
        random_state: Random seed for reproducible splitting.
        n_estimators: Number of trees in the forest.

    Returns:
        A tuple containing the fitted pipeline and evaluation metrics.
    """
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    fake_class_index = int(np.where(encoder.classes_ == "fake")[0][0])

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded_labels,
        test_size=test_size,
        random_state=random_state,
        stratify=encoded_labels,
    )

    model = build_random_forest_pipeline(n_estimators, random_state)
    model.fit(x_train, y_train)
    evaluation = evaluate_random_forest(model, x_test, y_test, fake_class_index)

    model.label_encoder = encoder
    model.positive_label = "fake"
    return model, evaluation


def evaluate_random_forest(
    model: Pipeline,
    x_test: np.ndarray,
    y_test: np.ndarray,
    positive_label: int,
) -> RandomForestEvaluation:
    """Evaluate a fitted Random Forest model.

    Args:
        model: Fitted Random Forest pipeline.
        x_test: Test feature matrix.
        y_test: Encoded test labels.
        positive_label: Encoded class value representing fake audio.

    Returns:
        Evaluation metrics for the fitted model.
    """
    predictions = model.predict(x_test)
    class_order = list(model.named_steps["classifier"].classes_)
    probability_column = class_order.index(positive_label)
    probabilities = model.predict_proba(x_test)[:, probability_column]
    fpr, tpr, thresholds = roc_curve(y_test, probabilities, pos_label=positive_label)

    return RandomForestEvaluation(
        accuracy=accuracy_score(y_test, predictions),
        precision=precision_score(y_test, predictions, pos_label=positive_label),
        recall=recall_score(y_test, predictions, pos_label=positive_label),
        f1=f1_score(y_test, predictions, pos_label=positive_label),
        confusion_matrix=confusion_matrix(y_test, predictions),
        roc_auc=roc_auc_score(y_test, probabilities),
        false_positive_rate=fpr,
        true_positive_rate=tpr,
        thresholds=thresholds,
    )


def train_validate_test_random_forest(split_dataset, random_state: int = 42, n_estimators: int = 300):
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(split_dataset.y_train)
    y_validation = encoder.transform(split_dataset.y_validation)
    y_test = encoder.transform(split_dataset.y_test)
    positive = int(np.where(encoder.classes_ == "fake")[0][0])
    model = build_random_forest_pipeline(n_estimators, random_state)
    model.fit(split_dataset.x_train, y_train)
    validation = evaluate_random_forest(model, split_dataset.x_validation, y_validation, positive)
    test = evaluate_random_forest(model, split_dataset.x_test, y_test, positive)
    model.label_encoder = encoder
    model.positive_label = "fake"
    feature_names = get_feature_schema_names()
    if len(feature_names) != split_dataset.x_train.shape[1]:
        feature_names = [f"feature_{index}" for index in range(split_dataset.x_train.shape[1])]
    attach_model_metadata(model, model_type="random_forest", random_seed=random_state, feature_names=feature_names)
    return model, validation, test


def get_feature_importances(model: Pipeline) -> np.ndarray:
    """Return Random Forest feature-importance values.

    Args:
        model: Fitted Random Forest pipeline.

    Returns:
        One importance value per input feature column.
    """
    classifier = model.named_steps["classifier"]
    return classifier.feature_importances_.astype(np.float32)


def load_feature_names(dataset_dir: str | Path, feature_count: int) -> list[str]:
    """Load feature-vector names from the first labeled WAV file in a dataset.

    Args:
        dataset_dir: Root dataset folder.
        feature_count: Expected number of feature columns.

    Returns:
        Meaningful feature names when available, otherwise generic names.
    """
    root = Path(dataset_dir)
    for audio_path in sorted(root.rglob("*")):
        if audio_path.is_file() and audio_path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
            names = get_audio_feature_vector_names(audio_path)
            if len(names) == feature_count:
                return names
            break
    return [f"feature_{index}" for index in range(feature_count)]


def print_feature_importance(
    model: Pipeline,
    feature_names: list[str] | None = None,
    top_n: int = 20,
) -> None:
    """Print the most important Random Forest feature columns.

    Args:
        model: Fitted Random Forest pipeline.
        feature_names: Optional feature names matching model input columns.
        top_n: Maximum number of feature rows to print.
    """
    importances = get_feature_importances(model)
    if feature_names is None or len(feature_names) != len(importances):
        feature_names = [f"feature_{index}" for index in range(len(importances))]

    ranked = sorted(
        zip(feature_names, importances, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    print("Top Random Forest Feature Importances:")
    for name, importance in ranked[:top_n]:
        print(f"{name}: {importance:.6f}")


def print_evaluation(evaluation: RandomForestEvaluation) -> None:
    """Print Random Forest accuracy, precision, recall, F1, and ROC metrics."""
    print(f"Accuracy: {evaluation.accuracy:.4f}")
    print(f"Precision: {evaluation.precision:.4f}")
    print(f"Recall: {evaluation.recall:.4f}")
    print(f"F1: {evaluation.f1:.4f}")
    print("Confusion Matrix:")
    print(evaluation.confusion_matrix)
    print(f"ROC AUC: {evaluation.roc_auc:.4f}")


def save_model(model: Pipeline, model_path: str | Path) -> Path:
    """Save the trained Random Forest model with joblib.

    Args:
        model: Fitted Random Forest pipeline.
        model_path: Destination path for the model artifact.

    Returns:
        The saved model path.
    """
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return destination


if __name__ == "__main__":
    main()
