import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from preprocessing.audio_features import extract_mel_spectrogram
from preprocessing.audio_io import load_wav_audio
from training.train_cnn import (
    DEFAULT_GRAPH_DIR as CNN_GRAPH_DIR,
    load_tensorflow,
    normalize_spectrogram,
    pad_or_trim_spectrogram,
    save_training_graphs,
)
from training.train_svm import (
    DEFAULT_DATASET_DIR,
    SUPPORTED_AUDIO_EXTENSIONS,
    infer_label,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = BASE_DIR / "model" / "lstm"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "lstm_deepfake_detector.keras"
DEFAULT_CHECKPOINT_PATH = DEFAULT_MODEL_DIR / "checkpoints" / "best_lstm_model.keras"
DEFAULT_TENSORBOARD_DIR = DEFAULT_MODEL_DIR / "tensorboard"
DEFAULT_GRAPH_DIR = DEFAULT_MODEL_DIR / "graphs"


@dataclass(frozen=True)
class LstmDataset:
    """Container for LSTM-ready spectrogram sequences and labels."""

    features: np.ndarray
    labels: np.ndarray
    label_encoder: LabelEncoder


def main() -> None:
    """Train the LSTM deepfake audio classifier from command-line arguments."""
    args = parse_args()
    dataset = load_lstm_dataset(
        dataset_dir=args.dataset,
        sample_rate=args.sample_rate,
        n_mels=args.n_mels,
        max_frames=args.max_frames,
    )
    splits = split_lstm_dataset(
        dataset.features,
        dataset.labels,
        test_size=args.test_size,
        validation_size=args.validation_size,
        random_state=args.random_state,
    )

    model = build_lstm_model(
        input_shape=dataset.features.shape[1:],
        learning_rate=args.learning_rate,
    )
    history = train_lstm_model(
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
    save_lstm_artifacts(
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
    """Parse command-line arguments for LSTM model training."""
    parser = argparse.ArgumentParser(
        description="Train a TensorFlow/Keras LSTM for deepfake audio detection."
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


def load_lstm_dataset(
    dataset_dir: str | Path,
    sample_rate: int = 16_000,
    n_mels: int = 128,
    max_frames: int = 160,
) -> LstmDataset:
    """Load labeled WAV files and convert them into LSTM-ready sequences.

    Args:
        dataset_dir: Root dataset directory containing labeled WAV files.
        sample_rate: Sample rate used when loading audio.
        n_mels: Number of Mel bands per frame.
        max_frames: Fixed sequence length after padding or truncation.

    Returns:
        An `LstmDataset` containing 3D features, encoded labels, and label encoder.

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
            extract_lstm_input(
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

    return LstmDataset(
        features=np.stack(features).astype(np.float32),
        labels=encoded_labels,
        label_encoder=label_encoder,
    )


def extract_lstm_input(
    audio_path: str | Path,
    sample_rate: int = 16_000,
    n_mels: int = 128,
    max_frames: int = 160,
) -> np.ndarray:
    """Extract one normalized Mel spectrogram sequence for LSTM input.

    Args:
        audio_path: Path to a WAV audio file.
        sample_rate: Sample rate used when loading audio.
        n_mels: Number of Mel bands per time step.
        max_frames: Fixed sequence length after padding or truncation.

    Returns:
        A NumPy array with shape `(max_frames, n_mels)`.
    """
    audio, sr = load_wav_audio(audio_path, sample_rate=sample_rate)
    mel = extract_mel_spectrogram(audio, sr, n_mels=n_mels, as_db=True)
    mel = pad_or_trim_spectrogram(mel, max_frames=max_frames)
    mel = normalize_spectrogram(mel)
    return mel.T.astype(np.float32)


def split_lstm_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Split LSTM tensors into training, validation, and testing sets."""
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


def build_lstm_model(input_shape: tuple[int, int], learning_rate: float = 0.001):
    """Build a TensorFlow/Keras LSTM for binary deepfake audio detection.

    Args:
        input_shape: Input sequence shape `(time_steps, mel_features)`.
        learning_rate: Adam optimizer learning rate.

    Returns:
        A compiled Keras model.
    """
    tf = load_tensorflow()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Bidirectional(
                tf.keras.layers.LSTM(128, return_sequences=True)
            ),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64)),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.30),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm_callbacks(
    checkpoint_path: str | Path,
    tensorboard_dir: str | Path,
    patience: int = 8,
) -> list[Any]:
    """Build Keras callbacks for LSTM early stopping, checkpoints, and TensorBoard."""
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


def train_lstm_model(
    model,
    splits: dict[str, np.ndarray],
    epochs: int = 50,
    batch_size: int = 32,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    tensorboard_dir: str | Path = DEFAULT_TENSORBOARD_DIR,
    patience: int = 8,
):
    """Train a compiled LSTM model using validation and training callbacks."""
    callbacks = build_lstm_callbacks(checkpoint_path, tensorboard_dir, patience)
    return model.fit(
        splits["x_train"],
        splits["y_train"],
        validation_data=(splits["x_validation"], splits["y_validation"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
    )


def save_lstm_artifacts(
    model,
    model_path: str | Path,
    label_encoder: LabelEncoder,
    metadata: dict[str, Any],
) -> Path:
    """Save a trained LSTM model and companion metadata.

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
