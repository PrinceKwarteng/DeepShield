"""Manifest creation and read-only integrity checks for prepared WAV datasets."""
import argparse
import csv
import hashlib
from pathlib import Path
import soundfile as sf
from preprocessing.labels import normalize_dataset_label

SPLITS = ("train", "validation", "test")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def build_manifest(dataset_dir: str | Path, output_path: str | Path) -> Path:
    root, destination = Path(dataset_dir), Path(output_path)
    rows = []
    for split in SPLITS:
        for path in sorted((root / split).rglob("*.wav")) if (root / split).exists() else []:
            label = next((normalize_dataset_label(part) for part in path.relative_to(root).parts if normalize_dataset_label(part)), None)
            try:
                info = sf.info(path)
                duration, sample_rate = info.duration, info.samplerate
            except RuntimeError:
                duration, sample_rate = "", ""
            rows.append({"sample_id": path.stem, "source_path": str(path.relative_to(root)), "label": label or "", "split": split, "speaker_id": "", "source_group": "", "duration_seconds": duration, "sample_rate": sample_rate, "sha256": sha256(path)})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["sample_id", "source_path", "label", "split", "speaker_id", "source_group", "duration_seconds", "sample_rate", "sha256"])
        writer.writeheader(); writer.writerows(rows)
    return destination

def validate_dataset(dataset_dir: str | Path, manifest_path: str | Path | None = None) -> dict:
    root = Path(dataset_dir); report = {"errors": [], "warnings": [], "counts": {}}
    hashes, groups = {}, {}
    for split in SPLITS:
        split_dir = root / split; labels = {"real": 0, "fake": 0}
        if not split_dir.exists(): report["errors"].append(f"Missing split: {split}"); continue
        for path in split_dir.rglob("*.wav"):
            label = next((normalize_dataset_label(part) for part in path.relative_to(split_dir).parts if normalize_dataset_label(part)), None)
            if label: labels[label] += 1
            try:
                info = sf.info(path)
                if info.samplerate <= 0 or info.duration <= 0: report["errors"].append(f"Invalid audio: {path}")
            except RuntimeError: report["errors"].append(f"Corrupt WAV: {path}"); continue
            hashes.setdefault(sha256(path), []).append(split)
        report["counts"][split] = labels
        if not all(labels.values()): report["errors"].append(f"Missing class in {split}")
    for checksum, checksum_splits in hashes.items():
        if len(set(checksum_splits)) > 1: report["errors"].append(f"Duplicate checksum across splits: {checksum}")
    for split, labels in report["counts"].items():
        total = sum(labels.values())
        if total and min(labels.values()) / total < .1: report["warnings"].append(f"Severe class imbalance in {split}")
    if manifest_path and Path(manifest_path).exists():
        with Path(manifest_path).open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                group = (row.get("source_group") or row.get("speaker_id") or "").strip()
                if group:
                    groups.setdefault(group, set()).add(row.get("split", ""))
        for group, group_splits in groups.items():
            if len(group_splits & set(SPLITS)) > 1:
                report["errors"].append(f"Source/speaker group overlaps splits: {group}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or validate a prepared DeepShield WAV dataset.")
    parser.add_argument("--dataset", default="dataset/processed")
    parser.add_argument("--manifest", default="dataset/processed/manifest.csv")
    parser.add_argument("--build-manifest", action="store_true")
    args = parser.parse_args()
    if args.build_manifest:
        print(f"Manifest written to: {build_manifest(args.dataset, args.manifest)}")
    report = validate_dataset(args.dataset, args.manifest)
    print("Dataset sample counts:")
    for split, counts in report["counts"].items(): print(f"  {split}: real={counts['real']} fake={counts['fake']}")
    for severity in ("errors", "warnings"):
        for item in report[severity]: print(f"{severity[:-1].upper()}: {item}")
    if report["errors"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
