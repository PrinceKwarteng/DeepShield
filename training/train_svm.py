import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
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
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from preprocessing.audio_features import extract_detection_features, get_feature_schema_names
from preprocessing.labels import normalize_dataset_label
from training.model_metadata import attach_model_metadata

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = BASE_DIR / "dataset"
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "svm_deepfake_detector.joblib"
DEFAULT_ROC_PATH = BASE_DIR / "model" / "svm_roc_curve.png"
SUPPORTED_AUDIO_EXTENSIONS = {".wav"}


@dataclass(frozen=True)
class EvaluationResult:
    """Container for SVM model evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: np.ndarray
    roc_auc: float
    false_positive_rate: np.ndarray
    true_positive_rate: np.ndarray
    thresholds: np.ndarray


@dataclass(frozen=True)
class SplitDataset:
    """Container for explicit train, validation, and test dataset splits."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def main() -> None:
    """Train and evaluate the SVM classifier from command-line arguments."""
    args = parse_args()
    dataset_dir = Path(args.dataset).resolve()
    model_path = Path(args.model_path).resolve()
    roc_path = Path(args.roc_path).resolve()

    split_dataset = load_split_dataset(dataset_dir)
    model, validation_evaluation, test_evaluation = train_validate_test_svm(
        split_dataset=split_dataset,
        random_state=args.random_state,
    )

    print("Validation Metrics:")
    print_evaluation(validation_evaluation)
    print("Test Metrics:")
    print_evaluation(test_evaluation)
    save_model(model, model_path)
    save_roc_curve_plot(test_evaluation, roc_path)
    print(f"Model saved to: {model_path}")
    print(f"ROC curve saved to: {roc_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for SVM training."""
    parser = argparse.ArgumentParser(
        description="Train a Support Vector Machine classifier for deepfake audio."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_DIR),
        help="Dataset folder containing labeled WAV audio.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_PATH),
        help="Path where the trained joblib model will be saved.",
    )
    parser.add_argument(
        "--roc-path",
        default=str(DEFAULT_ROC_PATH),
        help="Path where the ROC curve image will be saved.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_extracted_features(dataset_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load WAV files from a dataset folder and convert them into feature vectors.

    Args:
        dataset_dir: Root dataset directory. The loader infers labels from
            folder names such as `real`, `bonafide`, `fake`, `deepfake`, and
            `spoof`.

    Returns:
        A tuple containing the feature matrix `X` and label vector `y`.

    Raises:
        RuntimeError: If no valid labeled WAV files are found.
    """
    root = Path(dataset_dir)
    features: list[np.ndarray] = []
    labels: list[str] = []

    for audio_path in sorted(root.rglob("*")):
        if not audio_path.is_file() or audio_path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue

        label = infer_label(audio_path, root)
        if label is None:
            continue

        features.append(extract_detection_features(audio_path))
        labels.append(label)

    if not features:
        raise RuntimeError(
            "No labeled WAV files found. Expected folders named like real/fake, "
            "bonafide/spoof, or real/deepfake."
        )

    unique_labels = set(labels)
    if unique_labels != {"real", "fake"}:
        raise RuntimeError(
            f"Dataset must contain both real and fake classes. Found: {sorted(unique_labels)}"
        )

    return np.vstack(features).astype(np.float32), np.array(labels)


def load_split_dataset(dataset_dir: str | Path) -> SplitDataset:
    """Load features from explicit train, validation, and test split folders.

    Args:
        dataset_dir: Root folder containing `train`, `validation`, and `test`.

    Returns:
        SplitDataset with independent feature matrices and label vectors.
    """
    root = Path(dataset_dir)
    required_splits = ("train", "validation", "test")
    missing = [split for split in required_splits if not (root / split).exists()]
    if missing:
        raise RuntimeError(
            "Dataset must contain train, validation, and test folders. "
            f"Missing: {', '.join(missing)}"
        )

    x_train, y_train = load_extracted_features(root / "train")
    x_validation, y_validation = load_extracted_features(root / "validation")
    x_test, y_test = load_extracted_features(root / "test")

    return SplitDataset(
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        x_test=x_test,
        y_test=y_test,
    )


def infer_label(audio_path: Path, dataset_root: Path) -> str | None:
    """Infer a binary class label from an audio file's parent folder names.

    Args:
        audio_path: Path to a WAV file.
        dataset_root: Root folder used to compute relative path parts.

    Returns:
        `real`, `fake`, or `None` when no known label folder is present.
    """
    for part in audio_path.relative_to(dataset_root).parts:
        label = normalize_dataset_label(part)
        if label:
            return label
    return None


def build_svm_pipeline(random_state: int = 42) -> Pipeline:
    """Create the SVM training pipeline with scaling and calibrated probabilities."""
    base_svm = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        class_weight="balanced",
        random_state=random_state,
    )
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                CalibratedClassifierCV(base_svm, cv=3, method="sigmoid"),
            ),
        ]
    )


def train_and_evaluate_svm(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, EvaluationResult]:
    """Split data, train an SVM classifier, and evaluate it.

    Args:
        features: Feature matrix with shape `(samples, features)`.
        labels: Label vector containing `real` and `fake`.
        test_size: Fraction of samples reserved for testing.
        random_state: Random seed for reproducible splitting.

    Returns:
        A tuple containing the fitted SVM pipeline and evaluation result.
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

    model = build_svm_pipeline()
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    class_order = list(model.named_steps["classifier"].classes_)
    probability_column = class_order.index(fake_class_index)
    probabilities = model.predict_proba(x_test)[:, probability_column]
    fpr, tpr, thresholds = roc_curve(y_test, probabilities, pos_label=fake_class_index)

    evaluation = EvaluationResult(
        accuracy=accuracy_score(y_test, predictions),
        precision=precision_score(y_test, predictions, pos_label=fake_class_index),
        recall=recall_score(y_test, predictions, pos_label=fake_class_index),
        f1=f1_score(y_test, predictions, pos_label=fake_class_index),
        confusion_matrix=confusion_matrix(y_test, predictions),
        roc_auc=roc_auc_score(y_test, probabilities),
        false_positive_rate=fpr,
        true_positive_rate=tpr,
        thresholds=thresholds,
    )

    model.label_encoder = encoder
    model.positive_label = "fake"
    feature_names = get_feature_schema_names()
    if len(feature_names) != features.shape[1]:
        feature_names = [f"feature_{index}" for index in range(features.shape[1])]
    attach_model_metadata(model, model_type="svm", random_seed=random_state, feature_names=feature_names)
    return model, evaluation


def train_validate_test_svm(
    split_dataset: SplitDataset,
    random_state: int = 42,
) -> tuple[Pipeline, EvaluationResult, EvaluationResult]:
    """Train on train split, validate on validation split, and evaluate on test split.

    Args:
        split_dataset: Explicit train, validation, and test features.
        random_state: Random seed for the SVM base estimator.

    Returns:
        Fitted model, validation metrics, and final test metrics.
    """
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(split_dataset.y_train)
    y_validation = encoder.transform(split_dataset.y_validation)
    y_test = encoder.transform(split_dataset.y_test)
    fake_class_index = int(np.where(encoder.classes_ == "fake")[0][0])

    model = build_svm_pipeline(random_state=random_state)
    model.fit(split_dataset.x_train, y_train)

    validation_evaluation = evaluate_svm(
        model,
        split_dataset.x_validation,
        y_validation,
        fake_class_index,
    )
    test_evaluation = evaluate_svm(
        model,
        split_dataset.x_test,
        y_test,
        fake_class_index,
    )

    model.label_encoder = encoder
    model.positive_label = "fake"
    feature_names = get_feature_schema_names()
    if len(feature_names) != split_dataset.x_train.shape[1]:
        feature_names = [f"feature_{index}" for index in range(split_dataset.x_train.shape[1])]
    attach_model_metadata(model, model_type="svm", random_seed=random_state, feature_names=feature_names)
    return model, validation_evaluation, test_evaluation


def evaluate_svm(
    model: Pipeline,
    features: np.ndarray,
    labels: np.ndarray,
    positive_label: int,
) -> EvaluationResult:
    """Evaluate a fitted SVM model on one explicit dataset split."""
    predictions = model.predict(features)
    class_order = list(model.named_steps["classifier"].classes_)
    probability_column = class_order.index(positive_label)
    probabilities = model.predict_proba(features)[:, probability_column]
    fpr, tpr, thresholds = roc_curve(labels, probabilities, pos_label=positive_label)

    return EvaluationResult(
        accuracy=accuracy_score(labels, predictions),
        precision=precision_score(labels, predictions, pos_label=positive_label),
        recall=recall_score(labels, predictions, pos_label=positive_label),
        f1=f1_score(labels, predictions, pos_label=positive_label),
        confusion_matrix=confusion_matrix(labels, predictions),
        roc_auc=roc_auc_score(labels, probabilities),
        false_positive_rate=fpr,
        true_positive_rate=tpr,
        thresholds=thresholds,
    )


def print_evaluation(evaluation: EvaluationResult) -> None:
    """Print accuracy, precision, recall, F1, confusion matrix, and ROC details."""
    print(f"Accuracy: {evaluation.accuracy:.4f}")
    print(f"Precision: {evaluation.precision:.4f}")
    print(f"Recall: {evaluation.recall:.4f}")
    print(f"F1: {evaluation.f1:.4f}")
    print("Confusion Matrix:")
    print(evaluation.confusion_matrix)
    print(f"ROC AUC: {evaluation.roc_auc:.4f}")
    print("ROC Curve Points:")
    for fpr, tpr, threshold in zip(
        evaluation.false_positive_rate,
        evaluation.true_positive_rate,
        evaluation.thresholds,
    ):
        print(f"FPR={fpr:.4f}, TPR={tpr:.4f}, threshold={threshold:.4f}")


def save_model(model: Pipeline, model_path: str | Path) -> Path:
    """Save the trained SVM model pipeline with joblib.

    Args:
        model: Fitted SVM pipeline.
        model_path: Destination path for the model artifact.

    Returns:
        The saved model path.
    """
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return destination


def save_roc_curve_plot(evaluation: EvaluationResult, output_path: str | Path) -> Path:
    """Save the ROC curve as an image file.

    Args:
        evaluation: Evaluation result containing ROC curve values.
        output_path: Destination path for the image.

    Returns:
        The saved image path.
    """
    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5))
    plt.plot(
        evaluation.false_positive_rate,
        evaluation.true_positive_rate,
        label=f"SVM ROC AUC = {evaluation.roc_auc:.4f}",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("DeepShield SVM ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


if __name__ == "__main__":
    main()
