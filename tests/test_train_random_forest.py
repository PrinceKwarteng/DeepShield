import joblib
import numpy as np

from training.train_random_forest import (
    get_feature_importances,
    save_model,
    train_and_evaluate_random_forest,
)


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    real_features = np.tile(np.array([0.1, 0.2, 0.3], dtype=np.float32), (12, 1))
    fake_features = np.tile(np.array([1.1, 1.2, 1.3], dtype=np.float32), (12, 1))
    features = np.vstack([real_features, fake_features])
    labels = np.array(["real"] * 12 + ["fake"] * 12)
    return features, labels


def test_train_and_evaluate_random_forest_returns_metrics():
    features, labels = make_dataset()

    model, evaluation = train_and_evaluate_random_forest(
        features=features,
        labels=labels,
        test_size=0.25,
        random_state=42,
        n_estimators=20,
    )

    assert hasattr(model, "predict")
    assert 0.0 <= evaluation.accuracy <= 1.0
    assert 0.0 <= evaluation.precision <= 1.0
    assert 0.0 <= evaluation.recall <= 1.0
    assert 0.0 <= evaluation.f1 <= 1.0
    assert evaluation.confusion_matrix.shape == (2, 2)
    assert evaluation.false_positive_rate.size > 0
    assert evaluation.true_positive_rate.size > 0


def test_random_forest_feature_importances_match_feature_count():
    features, labels = make_dataset()
    model, _ = train_and_evaluate_random_forest(
        features,
        labels,
        test_size=0.25,
        n_estimators=20,
    )

    importances = get_feature_importances(model)

    assert importances.shape == (features.shape[1],)
    assert np.isclose(importances.sum(), 1.0)


def test_save_random_forest_model_writes_joblib_artifact(tmp_path):
    features, labels = make_dataset()
    model, _ = train_and_evaluate_random_forest(features, labels, n_estimators=20)
    model_path = tmp_path / "random_forest.joblib"

    saved_path = save_model(model, model_path)
    loaded_model = joblib.load(saved_path)

    assert saved_path.exists()
    assert hasattr(loaded_model, "predict")
