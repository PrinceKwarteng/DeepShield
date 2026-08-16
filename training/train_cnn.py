import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from preprocessing.audio_features import extract_mel_spectrogram
from preprocessing.audio_io import load_wav_audio
from training.train_svm import (
    DEFAULT_DATASET_DIR,
    SUPPORTED_AUDIO_EXTENSIONS,
    infer_label,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = BASE_DIR / "model" / "cnn"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "cnn_deepfake_detector.keras"
DEFAULT_CHECKPOINT_PATH = DEFAULT_MODEL_DIR / "checkpoints" / "best_cnn_model.keras"
DEFAULT_TENSORBOARD_DIR = DEFAULT_MODEL_DIR / "tensorboard"
DEFAULT_GRAPH_DIR = DEFAULT_MODEL_DIR / "graphs"


@dataclass(frozen=True)
class CnnDataset:
    """Container for CNN-ready spectrogram tensors and labels."""

    features: np.ndarray
    labels: np.ndarray
    label_encoder: LabelEncoder


def main() -> None:
    """Train the CNN deepfake audio classifier from command-line arguments."""
    args = parse_args()
    dataset = load_cnn_dataset(
        dataset_dir=args.dataset,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        max_frames=args.max_frames,
    )
    splits = split_cnn_dataset(
        dataset.features,
        dataset.labels,
        test_size=args.test_size,
        validation_size=args.validation_size,
        random_state=args.random_state,
    )

    model = build_cnn_model(
        input_shape=dataset.features.shape[1:],
        learning_rate=args.learning_rate,
    )
    history = train_cnn_model(
        model=model,
        splits=splits,
        epochs=args.epochs,
        batch_size=args.batch_size,
        checkpoint_path=args.checkpoint_path,
        tensorboard_dir=args.tensorboard_dir,
        patience=args.patience,
    )

    test_loss, test_accuracy = model.evaluate(splits["x_test"], splits["y_test"], verbose=0)
    predictions = model.predict(splits["x_test"], verbose=0).ravel()
    predicted_labels = (predictions >= 0.5).astype(np.int32)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("Classification Report:")
    print(
        classification_report(
            splits["y_test"],
            predicted_labels,
            target_names=dataset.label_encoder.classes_,
        )
    )
    print("Confusion Matrix:")
    print(confusion_matrix(splits["y_test"], predicted_labels))

    save_training_graphs(history, args.graph_dir)
    save_cnn_artifacts(
        model=model,
        model_path=args.model_path,
        label_encoder=dataset.label_encoder,
        metadata={
            "sample_rate": args.sample_rate,
            "n_mels": args.n_mels,
            "max_frames": args.max_frames,
            "class_names": dataset.label_encoder.classes_.tolist(),
        },
    )
    print(f"Model saved to: {Path(args.model_path).resolve()}")
    print(f"Best checkpoint saved to: {Path(args.checkpoint_path).resolve()}")
    print(f"TensorBoard logs saved to: {Path(args.tensorboard_dir).resolve()}")
    print(f"Accuracy/loss graphs saved to: {Path(args.graph_dir).resolve()}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for CNN model training."""
    parser = argparse.ArgumentParser(
        description="Train a TensorFlow/Keras CNN for deepfake audio detection."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--checkpoint-path", default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--tensorboard-dir", default=str(DEFAULT_TENSORBOARD_DIR))
    parser.add_argument("--graph-dir", default=str(DEFAULT_GRAPH_DIR))
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--max-frames", type=int, default=160)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_tensorflow() -> Any:
    """Import TensorFlow lazily and return the module.

    Returns:
        The imported TensorFlow module.

    Raises:
        RuntimeError: If TensorFlow is not installed in the active environment.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed or is not available for this Python version. "
            "Install a TensorFlow-supported Python version, such as Python 3.11 or "
            "3.12, then install tensorflow before running CNN training."
        ) from exc
    return tf


def load_cnn_dataset(
    dataset_dir: str | Path,
    sample_rate: int = 16_000,
    n_mels: int = 128,
    max_frames: int = 160,
) -> CnnDataset:
    """Load labeled WAV files and convert them into CNN-ready Mel spectrograms.

    Args:
        dataset_dir: Root dataset directory containing labeled WAV files.
        sample_rate: Sample rate used when loading audio.
        n_mels: Number of Mel bands per spectrogram.
        max_frames: Fixed number of time frames after padding or truncation.

    Returns:
        A `CnnDataset` containing 4D features, encoded labels, and label encoder.

    Raises:
        RuntimeError: If no labeled WAV files are found.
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

        features.append(
            extract_cnn_input(
                audio_path=audio_path,
                sample_rate=sample_rate,
                n_mels=n_mels,
                max_frames=max_frames,
            )
        )
        labels.append(label)

    if not features:
        raise RuntimeError(
            "No labeled WAV files found. Expected folders named like real/fake, "
            "bonafide/spoof, or real/deepfake."
        )

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels).astype(np.int32)
    if set(label_encoder.classes_) != {"fake", "real"}:
        raise RuntimeError(
            f"Dataset must contain both fake and real classes. Found: "
            f"{label_encoder.classes_.tolist()}"
        )

    return CnnDataset(
        features=np.stack(features).astype(np.float32),
        labels=encoded_labels,
        label_encoder=label_encoder,
    )


def extract_cnn_input(
    audio_path: str | Path,
    sample_rate: int = 16_000,
    n_mels: int = 128,
    max_frames: int = 160,
) -> np.ndarray:
    """Extract one normalized Mel spectrogram image for CNN input.

    Args:
        audio_path: Path to a WAV audio file.
        sample_rate: Sample rate used when loading audio.
        n_mels: Number of Mel bands.
        max_frames: Fixed number of time frames after padding or truncation.

    Returns:
        A NumPy array with shape `(n_mels, max_frames, 1)`.
    """
    audio, sr = load_wav_audio(audio_path, sample_rate=sample_rate)
    mel = extract_mel_spectrogram(audio, sr, n_mels=n_mels, as_db=True)
    mel = pad_or_trim_spectrogram(mel, max_frames=max_frames)
    mel = normalize_spectrogram(mel)
    return mel[..., np.newaxis].astype(np.float32)


def pad_or_trim_spectrogram(spectrogram: np.ndarray, max_frames: int) -> np.ndarray:
    """Pad or trim a spectrogram to a fixed frame count.

    Args:
        spectrogram: Mel spectrogram with shape `(n_mels, frames)`.
        max_frames: Desired number of time frames.

    Returns:
        A spectrogram with shape `(n_mels, max_frames)`.
    """
    current_frames = spectrogram.shape[1]
    if current_frames == max_frames:
        return spectrogram.astype(np.float32)
    if current_frames > max_frames:
        return spectrogram[:, :max_frames].astype(np.float32)

    padding = max_frames - current_frames
    return np.pad(spectrogram, ((0, 0), (0, padding)), mode="constant").astype(np.float32)


def normalize_spectrogram(spectrogram: np.ndarray) -> np.ndarray:
    """Normalize a spectrogram to zero mean and unit variance.

    Args:
        spectrogram: Input spectrogram matrix.

    Returns:
        Normalized spectrogram as a NumPy array.
    """
    mean = float(np.mean(spectrogram))
    std = float(np.std(spectrogram))
    if std == 0.0:
        return (spectrogram - mean).astype(np.float32)
    return ((spectrogram - mean) / std).astype(np.float32)


def split_cnn_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Split CNN tensors into training, validation, and testing sets.

    Args:
        features: CNN input tensor with shape `(samples, height, width, channels)`.
        labels: Encoded binary labels.
        test_size: Fraction of samples reserved for testing.
        validation_size: Fraction of total samples reserved for validation.
        random_state: Random seed for reproducible splitting.

    Returns:
        Dictionary containing `x_train`, `x_validation`, `x_test`, `y_train`,
        `y_validation`, and `y_test`.
    """
    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    validation_fraction = validation_size / (1.0 - test_size)
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation,
        y_train_validation,
        test_size=validation_fraction,
        random_state=random_state,
        stratify=y_train_validation,
    )
    return {
        "x_train": x_train,
        "x_validation": x_validation,
        "x_test": x_test,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
    }


def build_cnn_model(input_shape: tuple[int, int, int], learning_rate: float = 0.001):
    """Build a TensorFlow/Keras CNN for binary deepfake audio detection.

    Args:
        input_shape: Input spectrogram shape `(height, width, channels)`.
        learning_rate: Adam optimizer learning rate.

    Returns:
        A compiled Keras model.
    """
    tf = load_tensorflow()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.40),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_callbacks(
    checkpoint_path: str | Path,
    tensorboard_dir: str | Path,
    patience: int = 8,
) -> list[Any]:
    """Build Keras callbacks for early stopping, checkpoints, and TensorBoard.

    Args:
        checkpoint_path: Path for the best model checkpoint.
        tensorboard_dir: Directory for TensorBoard event logs.
        patience: Number of epochs without validation-loss improvement before
            early stopping.

    Returns:
        List of Keras callbacks.
    """
    tf = load_tensorflow()
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    tensorboard = Path(tensorboard_dir)
    tensorboard.mkdir(parents=True, exist_ok=True)

    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(tensorboard)),
    ]


def train_cnn_model(
    model,
    splits: dict[str, np.ndarray],
    epochs: int = 50,
    batch_size: int = 32,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    tensorboard_dir: str | Path = DEFAULT_TENSORBOARD_DIR,
    patience: int = 8,
):
    """Train a compiled CNN model using validation and training callbacks.

    Args:
        model: Compiled Keras model.
        splits: Dictionary returned by `split_cnn_dataset`.
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        checkpoint_path: Path for best model checkpoint.
        tensorboard_dir: Directory for TensorBoard logs.
        patience: Early-stopping patience.

    Returns:
        Keras `History` object.
    """
    callbacks = build_callbacks(checkpoint_path, tensorboard_dir, patience)
    return model.fit(
        splits["x_train"],
        splits["y_train"],
        validation_data=(splits["x_validation"], splits["y_validation"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
    )


def save_training_graphs(history, output_dir: str | Path) -> list[Path]:
    """Save accuracy and loss graphs from a Keras training history.

    Args:
        history: Keras `History` object.
        output_dir: Directory where graph images are saved.

    Returns:
        Paths to the generated graph images.
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    history_data = history.history
    accuracy_path = plot_metric(
        history_data,
        train_key="accuracy",
        validation_key="val_accuracy",
        title="CNN Training Accuracy",
        ylabel="Accuracy",
        output_path=destination / "accuracy.png",
    )
    loss_path = plot_metric(
        history_data,
        train_key="loss",
        validation_key="val_loss",
        title="CNN Training Loss",
        ylabel="Loss",
        output_path=destination / "loss.png",
    )
    return [accuracy_path, loss_path]


def plot_metric(
    history_data: dict[str, list[float]],
    train_key: str,
    validation_key: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
) -> Path:
    """Plot one training metric and save it as an image.

    Args:
        history_data: Dictionary from `History.history`.
        train_key: Key for training metric values.
        validation_key: Key for validation metric values.
        title: Plot title.
        ylabel: Y-axis label.
        output_path: Destination image path.

    Returns:
        Saved image path.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history_data.get(train_key, [])) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history_data.get(train_key, []), label=f"Training {ylabel}")
    plt.plot(epochs, history_data.get(validation_key, []), label=f"Validation {ylabel}")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(destination, dpi=150)
    plt.close()
    return destination


def save_cnn_artifacts(
    model,
    model_path: str | Path,
    label_encoder: LabelEncoder,
    metadata: dict[str, Any],
) -> Path:
    """Save a trained CNN model and companion metadata.

    Args:
        model: Trained Keras model.
        model_path: Destination path for the `.keras` model.
        label_encoder: Label encoder fitted on dataset labels.
        metadata: Additional preprocessing and class-name metadata.

    Returns:
        Path to the saved model.
    """
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    joblib.dump(
        {
            "label_encoder": label_encoder,
            "metadata": metadata,
        },
        destination.with_suffix(".metadata.joblib"),
    )
    return destination


if __name__ == "__main__":
    main()
