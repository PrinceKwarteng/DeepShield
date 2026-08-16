from types import SimpleNamespace

import numpy as np

from training.train_cnn import (
    normalize_spectrogram,
    pad_or_trim_spectrogram,
    plot_metric,
    save_training_graphs,
    split_cnn_dataset,
)


def test_pad_or_trim_spectrogram_trims_extra_frames():
    spectrogram = np.ones((128, 200), dtype=np.float32)

    trimmed = pad_or_trim_spectrogram(spectrogram, max_frames=160)

    assert trimmed.shape == (128, 160)


def test_pad_or_trim_spectrogram_pads_missing_frames():
    spectrogram = np.ones((128, 100), dtype=np.float32)

    padded = pad_or_trim_spectrogram(spectrogram, max_frames=160)

    assert padded.shape == (128, 160)
    assert np.allclose(padded[:, :100], 1.0)
    assert np.allclose(padded[:, 100:], 0.0)


def test_normalize_spectrogram_returns_zero_mean_unit_variance():
    spectrogram = np.arange(12, dtype=np.float32).reshape(3, 4)

    normalized = normalize_spectrogram(spectrogram)

    assert np.isclose(float(np.mean(normalized)), 0.0, atol=1e-6)
    assert np.isclose(float(np.std(normalized)), 1.0, atol=1e-6)


def test_split_cnn_dataset_returns_train_validation_test_sets():
    real_features = np.zeros((20, 8, 8, 1), dtype=np.float32)
    fake_features = np.ones((20, 8, 8, 1), dtype=np.float32)
    features = np.vstack([real_features, fake_features])
    labels = np.array([0] * 20 + [1] * 20)

    splits = split_cnn_dataset(
        features,
        labels,
        test_size=0.2,
        validation_size=0.2,
        random_state=42,
    )

    assert splits["x_train"].shape[0] == 24
    assert splits["x_validation"].shape[0] == 8
    assert splits["x_test"].shape[0] == 8
    assert splits["x_train"].shape[1:] == (8, 8, 1)


def test_plot_metric_saves_image(tmp_path):
    output_path = tmp_path / "accuracy.png"
    history_data = {
        "accuracy": [0.6, 0.8],
        "val_accuracy": [0.55, 0.75],
    }

    saved_path = plot_metric(
        history_data,
        train_key="accuracy",
        validation_key="val_accuracy",
        title="Accuracy",
        ylabel="Accuracy",
        output_path=output_path,
    )

    assert saved_path.exists()


def test_save_training_graphs_saves_accuracy_and_loss(tmp_path):
    history = SimpleNamespace(
        history={
            "accuracy": [0.6, 0.8],
            "val_accuracy": [0.55, 0.75],
            "loss": [0.9, 0.4],
            "val_loss": [1.0, 0.5],
        }
    )

    saved_paths = save_training_graphs(history, tmp_path)

    assert len(saved_paths) == 2
    assert all(path.exists() for path in saved_paths)
