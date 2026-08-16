import argparse

from preprocessing.audio_cleaning import preprocess_audio_file, preprocess_directory


def main() -> None:
    """Parse command-line arguments and run audio preprocessing."""
    args = parse_args()
    max_duration = None if args.max_duration <= 0 else args.max_duration

    if args.directory:
        processed_paths = preprocess_directory(
            input_dir=args.input,
            output_dir=args.output,
            target_sr=args.target_sr,
            max_duration=max_duration,
            apply_noise_reduction=not args.skip_noise_reduction,
        )
        print(f"Processed {len(processed_paths)} WAV files.")
        return

    output_path = preprocess_audio_file(
        input_path=args.input,
        output_path=args.output,
        target_sr=args.target_sr,
        max_duration=max_duration,
        apply_noise_reduction=not args.skip_noise_reduction,
    )
    print(f"Processed WAV saved to {output_path}")


def parse_args() -> argparse.Namespace:
    """Build and parse CLI arguments for the preprocessing script."""
    parser = argparse.ArgumentParser(
        description="Preprocess WAV audio for DeepShield model training."
    )
    parser.add_argument("--input", required=True, help="Input WAV file or directory.")
    parser.add_argument("--output", required=True, help="Output WAV file or directory.")
    parser.add_argument("--target-sr", type=int, default=16_000)
    parser.add_argument("--max-duration", type=float, default=5.0)
    parser.add_argument("--directory", action="store_true")
    parser.add_argument("--skip-noise-reduction", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
