"""Resumable, protocol-driven preparation for official ASVspoof 2019 LA data.

The tool never alters the source FLAC files.  It only considers samples named
in the official CM train/development protocols and maps those two partitions
directly to DeepShield train/validation respectively.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from preprocessing.audio_cleaning import PREPROCESSING_CONFIG, preprocess_audio_file
from preprocessing.audio_features import FEATURE_SCHEMA_VERSION, extract_detection_features, get_feature_schema_names

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_ROOT = BASE_DIR / "dataset" / "raw" / "asvspoof2019_la"
MANIFEST_DIR = BASE_DIR / "dataset" / "manifests"
CHECKSUM_FIELDS = ["file_id", "partition", "speaker_id", "label", "attack_id", "relative_path", "file_size", "sha256", "status"]
MANIFEST_FIELDS = ["sample_id", "original_file_id", "relative_source_path", "canonical_label", "original_label", "split", "speaker_id", "attack_id", "source_group", "duration_seconds", "sample_rate", "channels", "audio_format", "file_size", "sha256_checksum"]


def protocol_rows(raw_root: Path = RAW_ROOT) -> list[dict]:
    """Parse only the official CM train/dev protocols, preserving their split."""
    specs = (("train", "ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train", "LA_T_"),
             ("development", "ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev", "LA_D_"))
    rows: list[dict] = []
    for partition, protocol_name, directory, prefix in specs:
        protocol = raw_root / "metadata" / protocol_name
        with protocol.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"Malformed protocol row {protocol}:{line_number}")
                speaker_id, file_id, _, attack_id, label = parts
                if label not in {"bonafide", "spoof"} or not file_id.startswith(prefix):
                    raise ValueError(f"Invalid protocol row {protocol}:{line_number}")
                rows.append({"file_id": file_id, "partition": partition, "speaker_id": speaker_id,
                             "label": label, "attack_id": attack_id, "relative_path": f"original/{directory}/flac/{file_id}.flac"})
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_completed(checksum_path: Path) -> dict[str, dict]:
    if not checksum_path.exists():
        return {}
    with checksum_path.open(encoding="utf-8", newline="") as source:
        return {row["file_id"]: row for row in csv.DictReader(source) if row.get("status") == "ok" and row.get("sha256")}


def append_checksum(checksum_path: Path, row: dict) -> None:
    checksum_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not checksum_path.exists() or checksum_path.stat().st_size == 0
    with checksum_path.open("a", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=CHECKSUM_FIELDS)
        if is_new: writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CHECKSUM_FIELDS})
        destination.flush(); os.fsync(destination.fileno())


def audit(raw_root: Path, checksum_path: Path) -> tuple[list[dict], dict]:
    rows = protocol_rows(raw_root)
    completed = load_completed(checksum_path)
    outcomes: list[dict] = []
    for number, row in enumerate(rows, 1):
        prior = completed.get(row["file_id"])
        if prior:
            outcomes.append({**row, **prior})
            continue
        path = raw_root / row["relative_path"]
        result = {**row, "file_size": "", "sha256": "", "status": "ok"}
        try:
            if not path.exists(): result["status"] = "missing"
            elif path.stat().st_size == 0: result["status"] = "empty"
            else:
                result["file_size"] = path.stat().st_size
                info = sf.info(path)
                if info.frames <= 0 or info.samplerate <= 0: result["status"] = "corrupt"
                else: result["sha256"] = file_sha256(path)
        except Exception as error:  # recorded rather than hidden
            result["status"] = f"checksum_or_read_error:{type(error).__name__}"
        append_checksum(checksum_path, result)
        outcomes.append(result)
        if number % 250 == 0: print(f"Checksum audit: {number}/{len(rows)}", flush=True)
    return rows, {row["file_id"]: row for row in outcomes}


def duplicate_groups(rows: list[dict], audited: dict[str, dict]) -> dict[str, list[list[str]]]:
    hashes: dict[str, list[dict]] = defaultdict(list)
    for source in rows:
        result = audited.get(source["file_id"], {})
        if result.get("status") == "ok" and result.get("sha256"): hashes[result["sha256"]].append(source)
    grouped = {"within_train": [], "within_development": [], "cross_split": []}
    for same in hashes.values():
        partitions = {item["partition"] for item in same}
        ids = sorted(item["file_id"] for item in same)
        if len(same) > 1 and partitions == {"train"}: grouped["within_train"].append(ids)
        elif len(same) > 1 and partitions == {"development"}: grouped["within_development"].append(ids)
        elif len(partitions) > 1: grouped["cross_split"].append(ids)
    return grouped


def report_for(rows: list[dict], audited: dict[str, dict], raw_root: Path) -> dict:
    statuses = Counter(audited.get(row["file_id"], {}).get("status", "unprocessed") for row in rows)
    duplicates = duplicate_groups(rows, audited)
    ids = [row["file_id"] for row in rows]
    train_speakers = {row["speaker_id"] for row in rows if row["partition"] == "train"}
    dev_speakers = {row["speaker_id"] for row in rows if row["partition"] == "development"}
    dev_dir = raw_root / "original" / "ASVspoof2019_LA_dev" / "flac"
    excluded = len(list(dev_dir.glob("*.flac"))) - sum(row["partition"] == "development" for row in rows)
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "total_expected": len(rows),
            "total_processed": sum(statuses.values()), "total_successfully_hashed": statuses["ok"],
            "missing": statuses["missing"], "empty": statuses["empty"], "corrupt": statuses["corrupt"],
            "checksum_failures": sum(count for status, count in statuses.items() if status.startswith("checksum_or_read_error")),
            "within_train_duplicates": duplicates["within_train"], "within_development_duplicates": duplicates["within_development"],
            "cross_split_duplicates": duplicates["cross_split"], "duplicate_file_ids": sorted([item for item, count in Counter(ids).items() if count > 1]),
            "speaker_overlap": sorted(train_speakers & dev_speakers), "file_id_overlap": [],
            "excluded_unreferenced_development_files": excluded}


def audit_passes(report: dict) -> bool:
    return (report["total_expected"] == 50224 and report["total_successfully_hashed"] == 50224 and
            not any(report[key] for key in ("missing", "empty", "corrupt", "checksum_failures", "cross_split_duplicates", "speaker_overlap", "duplicate_file_ids")) and
            report["excluded_unreferenced_development_files"] == 142)


def write_manifest(rows: list[dict], audited: dict[str, dict], raw_root: Path, path: Path) -> list[dict]:
    path.parent.mkdir(parents=True, exist_ok=True); manifest_rows = []
    for source in rows:
        result = audited[source["file_id"]]; source_path = raw_root / source["relative_path"]
        info = sf.info(source_path)
        manifest_rows.append({"sample_id": source["file_id"], "original_file_id": source["file_id"], "relative_source_path": source["relative_path"],
            "canonical_label": "real" if source["label"] == "bonafide" else "fake", "original_label": source["label"],
            "split": "train" if source["partition"] == "train" else "validation", "speaker_id": source["speaker_id"], "attack_id": source["attack_id"],
            "source_group": source["speaker_id"], "duration_seconds": f"{info.duration:.6f}", "sample_rate": info.samplerate, "channels": info.channels,
            "audio_format": info.format, "file_size": result["file_size"], "sha256_checksum": result["sha256"]})
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=MANIFEST_FIELDS); writer.writeheader(); writer.writerows(manifest_rows)
    return manifest_rows


def processed_is_valid(path: Path) -> bool:
    try:
        info = sf.info(path)
        return path.stat().st_size > 0 and info.format == "WAV" and info.channels == 1 and info.samplerate == 16000 and 0 < info.duration <= 5.0
    except Exception: return False


def preprocess(manifest_rows: list[dict], raw_root: Path, output_root: Path, progress_path: Path) -> dict:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    for number, row in enumerate(manifest_rows, 1):
        destination = output_root / row["split"] / row["canonical_label"] / f"{row['sample_id']}.wav"
        if processed_is_valid(destination): counts["skipped"] += 1; continue
        try:
            preprocess_audio_file(raw_root / row["relative_source_path"], destination,
                                  target_sr=PREPROCESSING_CONFIG["target_sample_rate"], max_duration=PREPROCESSING_CONFIG["max_duration_seconds"],
                                  apply_noise_reduction=PREPROCESSING_CONFIG["apply_noise_reduction"])
            if not processed_is_valid(destination): raise RuntimeError("output validation failed")
            status = "processed"; counts["processed"] += 1
        except Exception as error:
            status = f"failed:{type(error).__name__}"; counts["failed"] += 1
        with progress_path.open("a", encoding="utf-8", newline="") as destination_log:
            if destination_log.tell() == 0: csv.DictWriter(destination_log, fieldnames=["sample_id", "status"]).writeheader()
            csv.DictWriter(destination_log, fieldnames=["sample_id", "status"]).writerow({"sample_id": row["sample_id"], "status": status})
        if number % 50 == 0: print(f"Preprocessing: {number}/{len(manifest_rows)} ({dict(counts)})", flush=True)
    counts["remaining"] = len(manifest_rows) - counts["processed"] - counts["skipped"] - counts["failed"]
    return dict(counts)


def validate_processed(manifest_rows: list[dict], output_root: Path) -> dict:
    failures, counts = [], Counter()
    for row in manifest_rows:
        path = output_root / row["split"] / row["canonical_label"] / f"{row['sample_id']}.wav"
        counts[f"{row['split']}/{row['canonical_label']}"] += int(path.exists() and processed_is_valid(path))
        if not processed_is_valid(path): failures.append(row["sample_id"])
    return {"counts": dict(counts), "failures": failures}


def feature_check(manifest_rows: list[dict], output_root: Path) -> dict:
    selected = {}
    for row in manifest_rows:
        key = f"{row['split']}/{row['canonical_label']}"
        selected.setdefault(key, row)
    results = {}
    schema = get_feature_schema_names()
    for key, row in selected.items():
        vector = extract_detection_features(output_root / row["split"] / row["canonical_label"] / f"{row['sample_id']}.wav")
        results[key] = {"feature_count": int(vector.size), "finite": bool(np.isfinite(vector).all()), "schema_version": FEATURE_SCHEMA_VERSION}
    return {"expected_feature_count": len(schema), "feature_schema_version": FEATURE_SCHEMA_VERSION, "samples": results,
            "passed": len(schema) == 424 and all(x["feature_count"] == 424 and x["finite"] for x in results.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and prepare official ASVspoof 2019 LA train/development data.")
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=BASE_DIR / "dataset" / "processed")
    parser.add_argument("--audit-only", action="store_true", help="Hash and report, but do not make a manifest or WAV copies.")
    args = parser.parse_args(); checksum_path = MANIFEST_DIR / "asvspoof2019_la_checksums.csv"; report_path = MANIFEST_DIR / "asvspoof2019_la_integrity_report.json"
    rows, audited = audit(args.raw_root, checksum_path); report = report_for(rows, audited, args.raw_root)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True); report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("total_expected", "total_successfully_hashed", "missing", "empty", "corrupt", "checksum_failures", "excluded_unreferenced_development_files")}, indent=2), flush=True)
    if not audit_passes(report): raise SystemExit("Integrity audit did not pass; no preprocessing was started.")
    if args.audit_only: return
    manifest_rows = write_manifest(rows, audited, args.raw_root, MANIFEST_DIR / "asvspoof2019_la_manifest.csv")
    result = preprocess(manifest_rows, args.raw_root, args.output_root, MANIFEST_DIR / "asvspoof2019_la_preprocessing_progress.csv")
    validation = validate_processed(manifest_rows, args.output_root)
    if validation["failures"]: raise SystemExit(f"Processed-data validation failed for {len(validation['failures'])} samples.")
    feature = feature_check(manifest_rows, args.output_root)
    (MANIFEST_DIR / "asvspoof2019_la_preparation_report.json").write_text(json.dumps({"preprocessing": result, "validation": validation, "feature_check": feature}, indent=2), encoding="utf-8")
    if not feature["passed"]: raise SystemExit("Feature compatibility check failed.")


if __name__ == "__main__": main()
