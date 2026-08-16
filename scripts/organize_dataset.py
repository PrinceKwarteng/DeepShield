import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from preprocessing.labels import normalize_dataset_label


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


@dataclass(frozen=True)
class SplitRatios:
    train: float
    validation: float
    test: float

    def validate(self) -> None:
        total = self.train + self.validation + self.test
        if round(total, 6) != 1:
            raise ValueError("Split ratios must add up to 1.0.")
        if min(self.train, self.validation, self.test) <= 0:
            raise ValueError("All split ratios must be greater than 0.")


def main() -> None:
    args = parse_args()
    ratios = SplitRatios(args.train_ratio, args.validation_ratio, args.test_ratio)
    ratios.validate()

    source_dir = Path(args.source).resolve()
    output_dir = Path(args.output).resolve()

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    samples = collect_samples(source_dir)
    if not samples["real"] or not samples["fake"]:
        raise RuntimeError(
            "Could not find both real and fake audio. Expected folders named like "
            "real/fake, bonafide/spoof, or deepfake/synthetic."
        )

    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    random_generator = random.Random(args.seed)
    summary = split_and_write(
        samples=samples,
        output_dir=output_dir,
        ratios=ratios,
        random_generator=random_generator,
        mode=args.mode,
    )

    print("Dataset organized successfully.")
    print(f"Source: {source_dir}")
    print(f"Output: {output_dir}")
    for split_name, labels in summary.items():
        print(
            f"{split_name}: real={labels['real']} fake={labels['fake']} "
            f"total={labels['real'] + labels['fake']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Organize deepfake audio data into train/validation/test folders."
    )
    parser.add_argument(
        "--source",
        default="dataset/raw",
        help="Folder containing source audio data.",
    )
    parser.add_argument(
        "--output",
        default="dataset/processed",
        help="Folder where organized splits will be created.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=("copy", "move"),
        default="copy",
        help="Copy or move files into the processed dataset.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete the output directory before creating a fresh split.",
    )
    return parser.parse_args()


def collect_samples(source_dir: Path) -> dict[str, list[Path]]:
    samples: dict[str, list[Path]] = {"real": [], "fake": []}

    for audio_path in source_dir.rglob("*"):
        if not audio_path.is_file() or audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue

        label = infer_label(audio_path, source_dir)
        if label:
            samples[label].append(audio_path)

    return samples


def infer_label(audio_path: Path, source_dir: Path) -> str | None:
    relative_parts = [part.lower() for part in audio_path.relative_to(source_dir).parts]

    for part in relative_parts:
        label = normalize_dataset_label(part)
        if label:
            return label

    return None


def split_and_write(
    samples: dict[str, list[Path]],
    output_dir: Path,
    ratios: SplitRatios,
    random_generator: random.Random,
    mode: str,
) -> dict[str, dict[str, int]]:
    summary = {
        "train": {"real": 0, "fake": 0},
        "validation": {"real": 0, "fake": 0},
        "test": {"real": 0, "fake": 0},
    }

    for label, paths in samples.items():
        shuffled = paths[:]
        random_generator.shuffle(shuffled)
        split_map = split_paths(shuffled, ratios)

        for split_name, split_paths_for_label in split_map.items():
            destination_dir = output_dir / split_name / label
            destination_dir.mkdir(parents=True, exist_ok=True)
            for source_path in split_paths_for_label:
                destination = unique_destination(destination_dir, source_path.name)
                if mode == "move":
                    shutil.move(str(source_path), destination)
                else:
                    shutil.copy2(source_path, destination)
            summary[split_name][label] = len(split_paths_for_label)

    return summary


def split_paths(paths: list[Path], ratios: SplitRatios) -> dict[str, list[Path]]:
    total = len(paths)
    train_end = int(total * ratios.train)
    validation_end = train_end + int(total * ratios.validation)

    return {
        "train": paths[:train_end],
        "validation": paths[train_end:validation_end],
        "test": paths[validation_end:],
    }


def unique_destination(destination_dir: Path, filename: str) -> Path:
    destination = destination_dir / filename
    if not destination.exists():
        return destination

    stem = destination.stem
    suffix = destination.suffix
    counter = 1
    while True:
        candidate = destination_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


if __name__ == "__main__":
    main()
