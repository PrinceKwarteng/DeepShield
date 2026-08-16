import csv
import numpy as np
import soundfile as sf

from preprocessing.audio_cleaning import PREPROCESSING_CONFIG, preprocess_detection_file
from preprocessing.audio_features import get_feature_schema_names
from preprocessing.labels import normalize_dataset_label, normalize_prediction_label
from scripts.dataset_integrity import build_manifest, validate_dataset
from training.model_metadata import attach_model_metadata


def write_wav(path):
    audio = np.zeros(16_000, dtype=np.float32)
    sf.write(path, audio, 16_000)


def test_label_aliases_and_prediction_labels_are_canonical():
    for alias in ("real", "bonafide", "bona-fide", "human", "genuine", "authentic"):
        assert normalize_dataset_label(alias) == "real"
        assert normalize_prediction_label(alias) == "real"
    for alias in ("fake", "spoof", "spoofed", "deepfake", "synthetic", "generated"):
        assert normalize_dataset_label(alias) == "fake"
        assert normalize_prediction_label(alias) == "deepfake"


def test_feature_schema_is_stable_and_matches_expected_vector_size():
    names = get_feature_schema_names()
    assert len(names) == 424
    assert names[:2] == ["mfcc_0_mean", "mfcc_0_std"]
    assert names[-2:] == ["mel_spectrogram_127_mean", "mel_spectrogram_127_std"]


def test_canonical_preprocessing_writes_the_production_configuration(tmp_path):
    source, output = tmp_path / "source.wav", tmp_path / "processed.wav"
    write_wav(source)
    preprocess_detection_file(source, output)
    info = sf.info(output)
    assert info.samplerate == PREPROCESSING_CONFIG["target_sample_rate"]
    assert info.duration <= PREPROCESSING_CONFIG["max_duration_seconds"]


def test_manifest_and_integrity_detect_cross_split_duplicates_and_group_overlap(tmp_path):
    root = tmp_path / "processed"
    for split in ("train", "validation", "test"):
        for label in ("real", "fake"):
            (root / split / label).mkdir(parents=True)
            write_wav(root / split / label / f"{split}_{label}.wav")
    duplicate = (root / "train" / "real" / "train_real.wav").read_bytes()
    (root / "test" / "real" / "copied.wav").write_bytes(duplicate)
    manifest = build_manifest(root, root / "manifest.csv")
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    next(row for row in rows if row["split"] == "train")["speaker_id"] = "speaker-1"
    next(row for row in rows if row["split"] == "validation")["speaker_id"] = "speaker-1"
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    report = validate_dataset(root, manifest)
    assert report["counts"]["train"] == {"real": 1, "fake": 1}
    assert any("Duplicate checksum" in error for error in report["errors"])
    assert any("Source/speaker group" in error for error in report["errors"])


def test_model_metadata_has_dataset_version_and_reproducibility_fields():
    class Model: pass
    model = Model()
    attach_model_metadata(model, model_type="svm", random_seed=42, feature_names=["feature_0"], dataset_version="dataset-v1")
    assert model.deepshield_metadata["dataset_version"] == "dataset-v1"
    assert model.deepshield_metadata["preprocessing"] == PREPROCESSING_CONFIG
