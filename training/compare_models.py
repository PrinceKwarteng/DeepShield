"""Train candidate models on train, compare on validation, and test one selected candidate."""
import argparse
import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from training.train_random_forest import build_random_forest_pipeline, get_feature_importances
from training.train_svm import DEFAULT_DATASET_DIR, build_svm_pipeline, load_split_dataset
from training.model_metadata import attach_model_metadata
from preprocessing.audio_features import get_feature_schema_names

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_DIR = BASE_DIR / "model" / "reports"

def parse_args():
    parser = argparse.ArgumentParser(description="Compare DeepShield models using explicit dataset splits.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR)); parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--random-state", type=int, default=42); parser.add_argument("--n-estimators", type=int, default=300); parser.add_argument("--top-n", type=int, default=20)
    return parser.parse_args()

def evaluate_model(model_name, model, features, labels, positive_label):
    predictions = model.predict(features); classifier = model.named_steps["classifier"]
    probabilities = model.predict_proba(features)[:, list(classifier.classes_).index(positive_label)]
    report = classification_report(labels, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {"Model": model_name, "Accuracy": f"{accuracy_score(labels,predictions):.4f}", "Precision": f"{precision_score(labels,predictions,pos_label=positive_label,zero_division=0):.4f}", "Recall": f"{recall_score(labels,predictions,pos_label=positive_label,zero_division=0):.4f}", "F1": f"{f1_score(labels,predictions,pos_label=positive_label,zero_division=0):.4f}", "ROC_AUC": f"{roc_auc_score(labels,probabilities):.4f}", "Deepfake_Recall": f"{report[str(positive_label)]['recall']:.4f}", "False_Positives": str(int(matrix[0,1])), "False_Negatives": str(int(matrix[1,0]))}, matrix

def compare_split_dataset(split_dataset, random_state=42, n_estimators=300, feature_names=None):
    encoder = LabelEncoder(); y_train = encoder.fit_transform(split_dataset.y_train); y_validation = encoder.transform(split_dataset.y_validation); y_test = encoder.transform(split_dataset.y_test); positive = int(np.where(encoder.classes_ == "fake")[0][0])
    candidates = {"SVM": build_svm_pipeline(random_state), "Random Forest": build_random_forest_pipeline(n_estimators, random_state)}
    validation_rows, validation_matrices = [], {}
    for name, model in candidates.items():
        model.fit(split_dataset.x_train, y_train); model.label_encoder = encoder; model.positive_label = "fake"; attach_model_metadata(model, model_type=name.lower().replace(" ", "_"), random_seed=random_state, feature_names=get_feature_schema_names()); row, matrix = evaluate_model(name, model, split_dataset.x_validation, y_validation, positive); validation_rows.append(row); validation_matrices[name] = matrix
    selected = max(validation_rows, key=lambda row: float(row["F1"]))["Model"]
    final_model = candidates[selected]; test_row, test_matrix = evaluate_model(selected, final_model, split_dataset.x_test, y_test, positive)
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
