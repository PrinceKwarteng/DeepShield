import joblib
import numpy as np

from training.train_svm import save_model, train_and_evaluate_svm


def test_train_and_evaluate_svm_returns_metrics():
    real_features = np.tile(np.array([0.1, 0.2, 0.3], dtype=np.float32), (12, 1))
    fake_features = np.tile(np.array([1.1, 1.2, 1.3], dtype=np.float32), (12, 1))
    features = np.vstack([real_features, fake_features])
    labels = np.array(["real"] * 12 + ["fake"] * 12)

    model, evaluation = train_and_evaluate_svm(
        features=features,
        labels=labels,
        test_size=0.25,
        random_state=42,
    )

    assert hasattr(model, "predict")
    assert 0.0 <= evaluation.accuracy <= 1.0
    assert 0.0 <= evaluation.precision <= 1.0
    assert 0.0 <= evaluation.recall <= 1.0
    assert 0.0 <= evaluation.f1 <= 1.0
    assert evaluation.confusion_matrix.shape == (2, 2)
    assert evaluation.false_positive_rate.size > 0
    assert evaluation.true_positive_rate.size > 0


def test_save_model_writes_joblib_artifact(tmp_path):
    real_features = np.tile(np.array([0.1, 0.2, 0.3], dtype=np.float32), (10, 1))
    fake_features = np.tile(np.array([1.1, 1.2, 1.3], dtype=np.float32), (10, 1))
    features = np.vstack([real_features, fake_features])
    labels = np.array(["real"] * 10 + ["fake"] * 10)
    model, _ = train_and_evaluate_svm(features, labels, test_size=0.2)
    model_path = tmp_path / "svm.joblib"

    saved_path = save_model(model, model_path)
    loaded_model = joblib.load(saved_path)

    assert saved_path.exists()
    assert hasattr(loaded_model, "predict")
