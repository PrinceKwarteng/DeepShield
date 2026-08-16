"""Train candidate models on train, compare on validation, and test one selected candidate."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder
from training.train_random_forest import build_random_forest_pipeline, get_feature_importances
from training.train_svm import DEFAULT_DATASET_DIR, build_svm_pipeline, load_split_dataset
from training.model_metadata import attach_model_metadata
from preprocessing.audio_features import get_feature_schema_names

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_DIR = BASE_DIR / "model" / "reports"


@dataclass(frozen=True)
class SemanticClassResolution:
    """Map a human-readable class label to the fitted model's probability column."""

    semantic_label: object
    encoded_label: object
    probability_column: int
    probability_class_order: tuple


@dataclass(frozen=True)
class ModelEvaluationDetails:
    """Reusable predictions and evidence from one evaluation pass."""

    metrics: dict
    confusion_matrix: np.ndarray
    encoded_labels: np.ndarray
    encoded_predictions: np.ndarray
    binary_labels: np.ndarray
    binary_predictions: np.ndarray
    positive_probabilities: np.ndarray
    positive_class: SemanticClassResolution
    negative_class: SemanticClassResolution


def _probability_class_order(model) -> np.ndarray:
    """Return the class order used by ``predict_proba``."""
    class_order = getattr(model, "classes_", None)
    if class_order is None and hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier")
        class_order = getattr(classifier, "classes_", None)
    if class_order is None:
        raise ValueError("The fitted model does not expose the class order used by predict_proba.")
    return np.asarray(class_order)


def resolve_semantic_class(model, semantic_label) -> SemanticClassResolution:
    """Resolve a semantic label through the fitted encoder and estimator classes.

    ``LabelEncoder`` sorts ``fake`` before ``real``, so fake is usually encoded as
    zero.  The estimator's probability columns may have a different order.  This
    helper deliberately performs both lookups instead of treating encoded class 1
    or a fixed probability column as the security-positive class.
    """
    encoder = getattr(model, "label_encoder", None)
    encoder_classes = getattr(encoder, "classes_", None)
    if encoder_classes is None:
        raise ValueError("The fitted model does not expose label_encoder.classes_.")

    encoder_classes = np.asarray(encoder_classes)
    matches = np.flatnonzero(encoder_classes == semantic_label)
    if matches.size != 1:
        available = ", ".join(str(label) for label in encoder_classes)
        raise ValueError(f"Semantic class {semantic_label!r} is not uniquely present; available classes: {available}.")

    if hasattr(encoder, "transform"):
        encoded_label = encoder.transform([semantic_label])[0]
    else:
        encoded_label = int(matches[0])

    probability_class_order = _probability_class_order(model)
    probability_matches = np.flatnonzero(probability_class_order == encoded_label)
    if probability_matches.size != 1:
        raise ValueError(
            f"Encoded class {encoded_label!r} for {semantic_label!r} is not uniquely present "
            "in the fitted model's probability class order."
        )
    return SemanticClassResolution(
        semantic_label=semantic_label,
        encoded_label=encoded_label,
        probability_column=int(probability_matches[0]),
        probability_class_order=tuple(probability_class_order.tolist()),
    )


def semantic_class_probabilities(model, features, semantic_label):
    """Return P(semantic_label), never a positionally assumed probability column."""
    resolution = resolve_semantic_class(model, semantic_label)
    probabilities = np.asarray(model.predict_proba(features))
    if probabilities.ndim != 2 or resolution.probability_column >= probabilities.shape[1]:
        raise ValueError("predict_proba returned data inconsistent with the fitted class order.")
    return probabilities[:, resolution.probability_column], resolution


def _semantic_label_from_argument(model, positive_label):
    """Accept old encoded callers while making semantic labels the canonical API."""
    encoder = model.label_encoder
    encoder_classes = np.asarray(encoder.classes_)
    if np.any(encoder_classes == positive_label):
        return positive_label
    try:
        return encoder.inverse_transform([positive_label])[0]
    except (TypeError, ValueError) as error:
        raise ValueError(f"Unknown positive class {positive_label!r}.") from error


def _encoded_labels(labels, encoder) -> np.ndarray:
    values = np.asarray(labels)
    if values.size and all(value in set(encoder.classes_.tolist()) for value in values.tolist()):
        return np.asarray(encoder.transform(values))
    return values


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0

def parse_args():
    parser = argparse.ArgumentParser(description="Compare DeepShield models using explicit dataset splits.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR)); parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--random-state", type=int, default=42); parser.add_argument("--n-estimators", type=int, default=300); parser.add_argument("--top-n", type=int, default=20)
    return parser.parse_args()

def evaluate_model_details(model_name, model, features, labels, positive_label="fake") -> ModelEvaluationDetails:
    """Evaluate once and retain the values needed for tables and curves.

    The confusion matrix is always oriented as rows=actual and
    columns=predicted in the order ``[negative (real), positive (fake)]``.
    Therefore its cells map directly to ``[[TN, FP], [FN, TP]]``.
    """
    semantic_positive = _semantic_label_from_argument(model, positive_label)
    probabilities, positive = semantic_class_probabilities(model, features, semantic_positive)
    encoder = model.label_encoder
    semantic_classes = np.asarray(encoder.classes_)
    negative_classes = semantic_classes[semantic_classes != semantic_positive]
    if semantic_classes.size != 2 or negative_classes.size != 1:
        raise ValueError("DeepShield evaluation requires exactly one positive and one negative semantic class.")
    semantic_negative = negative_classes[0]
    negative = resolve_semantic_class(model, semantic_negative)

    encoded_labels = _encoded_labels(labels, encoder)
    encoded_predictions = _encoded_labels(model.predict(features), encoder)
    binary_labels = (encoded_labels == positive.encoded_label).astype(np.uint8)
    binary_predictions = (encoded_predictions == positive.encoded_label).astype(np.uint8)
    matrix = confusion_matrix(binary_labels, binary_predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    fake_precision = precision_score(binary_labels, binary_predictions, pos_label=1, zero_division=0)
    fake_recall = recall_score(binary_labels, binary_predictions, pos_label=1, zero_division=0)
    fake_f1 = f1_score(binary_labels, binary_predictions, pos_label=1, zero_division=0)
    real_precision = precision_score(binary_labels, binary_predictions, pos_label=0, zero_division=0)
    real_recall = recall_score(binary_labels, binary_predictions, pos_label=0, zero_division=0)
    real_f1 = f1_score(binary_labels, binary_predictions, pos_label=0, zero_division=0)
    fake_support = int(binary_labels.sum())
    real_support = int(binary_labels.size - fake_support)

    row = {
        "Model": model_name,
        "Positive_Class": str(semantic_positive),
        "Negative_Class": str(semantic_negative),
        "Probability_Class_Order": "|".join(str(value) for value in positive.probability_class_order),
        "Positive_Probability_Column": str(positive.probability_column),
        "Accuracy": f"{accuracy_score(binary_labels, binary_predictions):.4f}",
        "Precision": f"{fake_precision:.4f}",
        "Recall": f"{fake_recall:.4f}",
        "F1": f"{fake_f1:.4f}",
        "Macro_Precision": f"{precision_score(binary_labels, binary_predictions, average='macro', zero_division=0):.4f}",
        "Macro_Recall": f"{recall_score(binary_labels, binary_predictions, average='macro', zero_division=0):.4f}",
        "Macro_F1": f"{f1_score(binary_labels, binary_predictions, average='macro', zero_division=0):.4f}",
        "Weighted_Precision": f"{precision_score(binary_labels, binary_predictions, average='weighted', zero_division=0):.4f}",
        "Weighted_Recall": f"{recall_score(binary_labels, binary_predictions, average='weighted', zero_division=0):.4f}",
        "Weighted_F1": f"{f1_score(binary_labels, binary_predictions, average='weighted', zero_division=0):.4f}",
        "ROC_AUC": f"{roc_auc_score(binary_labels, probabilities):.4f}",
        "Average_Precision": f"{average_precision_score(binary_labels, probabilities):.4f}",
        "Real_Precision": f"{real_precision:.4f}",
        "Real_Recall": f"{real_recall:.4f}",
        "Real_F1": f"{real_f1:.4f}",
        "Real_Support": str(real_support),
        "Fake_Precision": f"{fake_precision:.4f}",
        "Fake_Recall": f"{fake_recall:.4f}",
        "Fake_F1": f"{fake_f1:.4f}",
        "Fake_Support": str(fake_support),
        "TN": str(tn),
        "FP": str(fp),
        "FN": str(fn),
        "TP": str(tp),
        "Fake_False_Negatives": str(fn),
        "Fake_False_Negative_Rate": f"{_rate(fn, fn + tp):.4f}",
        "Real_False_Positives": str(fp),
        "Real_False_Positive_Rate": f"{_rate(fp, fp + tn):.4f}",
        # Backward-compatible report columns, now using the explicit fake-positive orientation.
        "Deepfake_Recall": f"{fake_recall:.4f}",
        "False_Positives": str(fp),
        "False_Negatives": str(fn),
    }
    return ModelEvaluationDetails(
        metrics=row,
        confusion_matrix=matrix,
        encoded_labels=encoded_labels,
        encoded_predictions=encoded_predictions,
        binary_labels=binary_labels,
        binary_predictions=binary_predictions,
        positive_probabilities=probabilities,
        positive_class=positive,
        negative_class=negative,
    )


def evaluate_model(model_name, model, features, labels, positive_label="fake"):
    """Compatibility wrapper returning the historical ``(row, matrix)`` pair."""
    details = evaluate_model_details(model_name, model, features, labels, positive_label)
    return details.metrics, details.confusion_matrix

def compare_split_dataset(split_dataset, random_state=42, n_estimators=300, feature_names=None):
    encoder = LabelEncoder(); y_train = encoder.fit_transform(split_dataset.y_train); y_validation = encoder.transform(split_dataset.y_validation); y_test = encoder.transform(split_dataset.y_test)
    candidates = {"SVM": build_svm_pipeline(random_state), "Random Forest": build_random_forest_pipeline(n_estimators, random_state)}
    validation_rows, validation_matrices = [], {}
    for name, model in candidates.items():
        model.fit(split_dataset.x_train, y_train); model.label_encoder = encoder; model.positive_label = "fake"; attach_model_metadata(model, model_type=name.lower().replace(" ", "_"), random_seed=random_state, feature_names=get_feature_schema_names()); row, matrix = evaluate_model(name, model, split_dataset.x_validation, y_validation, "fake"); validation_rows.append(row); validation_matrices[name] = matrix
    selected = max(validation_rows, key=lambda row: float(row["F1"]))["Model"]
    final_model = candidates[selected]; test_row, test_matrix = evaluate_model(selected, final_model, split_dataset.x_test, y_test, "fake")
    importances = get_feature_importances(candidates["Random Forest"]); names = feature_names or get_feature_schema_names()
    if len(names) != len(importances): names = [f"feature_{index}" for index in range(len(importances))]
    importance_rows = build_importance_rows(names, importances)
    return {"validation_metrics": validation_rows, "validation_confusion_matrices": validation_matrices, "selected_model": selected, "test_metrics": test_row, "test_confusion_matrix": test_matrix, "final_model": final_model, "feature_importance": importance_rows, "feature_group_importance": build_feature_group_importance(importance_rows)}

def compare_models(features, labels, feature_names=None, test_size=.2, random_state=42, n_estimators=300):
    """Legacy in-memory helper; use compare_split_dataset for research experiments."""
    from sklearn.model_selection import train_test_split
    x_train,x_val,y_train,y_val=train_test_split(features,labels,test_size=test_size,random_state=random_state,stratify=labels)
    class Split: pass
    split=Split(); split.x_train=x_train; split.y_train=y_train; split.x_validation=x_val; split.y_validation=y_val; split.x_test=x_val; split.y_test=y_val
    result=compare_split_dataset(split,random_state,n_estimators,feature_names)
    return {"metrics":result["validation_metrics"],"confusion_matrices":result["validation_confusion_matrices"],"feature_importance":result["feature_importance"],"feature_group_importance":result["feature_group_importance"],"svm_model":None,"random_forest_model":None}

def build_importance_rows(feature_names, importances): return sorted(({"Feature":n,"Importance":f"{i:.8f}"} for n,i in zip(feature_names,importances,strict=True)),key=lambda r:float(r["Importance"]),reverse=True)
def infer_feature_group(name):
    for group in ("delta_delta_mfcc","delta_mfcc","mel_spectrogram","spectral_centroid","spectral_bandwidth","spectral_contrast","spectral_rolloff","zero_crossing_rate","rms_energy","chroma","mfcc"):
        if name.startswith(group): return group
    return "unknown"
def build_feature_group_importance(rows):
    totals={}
    for row in rows: totals[infer_feature_group(row["Feature"])]=totals.get(infer_feature_group(row["Feature"]),0)+float(row["Importance"])
    return sorted(({"Feature Group":key,"Total Importance":f"{value:.8f}"} for key,value in totals.items()),key=lambda r:float(r["Total Importance"]),reverse=True)
def save_metrics_table(rows, output_path): return save_table(rows,output_path)
def save_importance_table(rows, output_path): return save_table(rows,output_path)
def save_table(rows, output_path):
    path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True)
    if rows:
        with path.open("w",newline="",encoding="utf-8") as file: writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return path
def main():
    args=parse_args(); result=compare_split_dataset(load_split_dataset(args.dataset),args.random_state,args.n_estimators); report=Path(args.report_dir); report.mkdir(parents=True,exist_ok=True); save_metrics_table(result["validation_metrics"],report/"validation_model_metrics.csv"); save_metrics_table([result["test_metrics"]],report/"final_test_metrics.csv"); save_importance_table(result["feature_importance"],report/"random_forest_feature_importance.csv"); print(f"Selected on validation: {result['selected_model']}"); print("Final test evaluation completed.")
if __name__=="__main__": main()
