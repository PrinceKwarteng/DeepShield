from pathlib import Path

import librosa
import numpy as np

from preprocessing.audio_io import load_audio, load_wav_audio, save_wav_audio

PREPROCESSING_CONFIG = {
    "target_sample_rate": 16_000,
    "max_duration_seconds": 5.0,
    "apply_noise_reduction": True,
    "mono": True,
    "normalize_volume": True,
    "remove_silence": True,
}


def normalize_volume(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Normalize a waveform to a target peak amplitude.

    Args:
        audio: Input audio waveform.
        target_peak: Peak amplitude after normalization, between 0 and 1.

    Returns:
        The normalized audio waveform. Silent audio is returned unchanged.
    """
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak == 0.0:
        return audio.astype(np.float32)
    normalized = audio * (target_peak / peak)
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def remove_silence(
    audio: np.ndarray,
    top_db: int = 30,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Remove low-energy silent sections from a waveform.

    Args:
        audio: Input audio waveform.
        top_db: Silence threshold in decibels below the peak signal.
        frame_length: Analysis frame size used by librosa.
        hop_length: Hop size used by librosa.

    Returns:
        Audio with silent intervals removed. If no non-silent intervals are
        found, the original audio is returned.
    """
    intervals = librosa.effects.split(
        audio,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    if intervals.size == 0:
        return audio.astype(np.float32)
    return np.concatenate([audio[start:end] for start, end in intervals]).astype(np.float32)


def resample_audio(audio: np.ndarray, original_sr: int, target_sr: int = 16_000) -> np.ndarray:
    """Resample audio to the target sample rate.

    Args:
        audio: Input audio waveform.
        original_sr: Current sample rate of the waveform.
        target_sr: Desired output sample rate.

    Returns:
        Resampled audio. If the sample rates match, the input audio is returned.
    """
    if original_sr == target_sr:
        return audio.astype(np.float32)
    return librosa.resample(audio, orig_sr=original_sr, target_sr=target_sr).astype(np.float32)


def reduce_background_noise(
    audio: np.ndarray,
    sample_rate: int,
    noise_duration: float = 0.5,
    reduction_strength: float = 0.85,
) -> np.ndarray:
    """Reduce steady background noise using a simple spectral gate.

    Args:
        audio: Input audio waveform.
        sample_rate: Sample rate of the waveform.
        noise_duration: Number of seconds from the beginning used as a noise
            profile. This works best when the clip starts with room tone.
        reduction_strength: Amount of estimated noise to subtract from each
            frequency bin, between 0 and 1.

    Returns:
        A denoised waveform. This lightweight method reduces steady noise but
        will not remove complex overlapping speech or sudden transient sounds.
    """
    if audio.size == 0:
        return audio.astype(np.float32)

    noise_sample_count = max(1, int(sample_rate * noise_duration))
    noise_clip = audio[: min(noise_sample_count, audio.size)]
    if noise_clip.size < 2:
        return audio.astype(np.float32)

    stft = librosa.stft(audio)
    magnitude, phase = librosa.magphase(stft)
    noise_magnitude = np.mean(np.abs(librosa.stft(noise_clip)), axis=1, keepdims=True)
    cleaned_magnitude = magnitude - (noise_magnitude * reduction_strength)
    cleaned_magnitude = np.maximum(cleaned_magnitude, magnitude * 0.08)
    cleaned_stft = cleaned_magnitude * phase
    cleaned = librosa.istft(cleaned_stft, length=len(audio))
    return cleaned.astype(np.float32)


def trim_clip(audio: np.ndarray, sample_rate: int, max_duration: float | None = 5.0) -> np.ndarray:
    """Trim an audio clip to a maximum duration.

    Args:
        audio: Input audio waveform.
        sample_rate: Sample rate of the waveform.
        max_duration: Maximum output duration in seconds. Use `None` to skip
            duration trimming.

    Returns:
        The trimmed audio waveform.
    """
    if max_duration is None:
        return audio.astype(np.float32)
    max_samples = int(sample_rate * max_duration)
    return audio[:max_samples].astype(np.float32)


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int,
    target_sr: int = 16_000,
    max_duration: float | None = 5.0,
    apply_noise_reduction: bool = True,
) -> tuple[np.ndarray, int]:
    """Run the standard DeepShield preprocessing pipeline on a waveform.

    Args:
        audio: Input audio waveform.
        sample_rate: Current sample rate of the waveform.
        target_sr: Target sample rate for model training and inference.
        max_duration: Maximum output duration in seconds.
        apply_noise_reduction: Whether to apply lightweight spectral denoising.

    Returns:
        A tuple containing the processed waveform and the target sample rate.
    """
    processed = resample_audio(audio, sample_rate, target_sr)
    processed = normalize_volume(processed)
    if apply_noise_reduction:
        processed = reduce_background_noise(processed, target_sr)
    processed = remove_silence(processed)
    processed = trim_clip(processed, target_sr, max_duration)
    processed = normalize_volume(processed)
    return processed.astype(np.float32), target_sr


def preprocess_audio_file(
    input_path: str | Path,
    output_path: str | Path,
    target_sr: int = 16_000,
    max_duration: float | None = 5.0,
    apply_noise_reduction: bool = True,
) -> Path:
    """Preprocess one WAV file and save the processed WAV output.

    Args:
        input_path: Source WAV file.
        output_path: Destination WAV file.
        target_sr: Target sample rate for the processed file.
        max_duration: Maximum output duration in seconds.
        apply_noise_reduction: Whether to apply lightweight spectral denoising.

    Returns:
        The saved output path.
    """
    # Dataset preparation may use official FLAC sources. Public inference
    # continues to call the WAV-only ``preprocess_for_detection`` path below.
    audio, sample_rate = load_audio(input_path)
    processed, processed_sr = preprocess_audio(
        audio=audio,
        sample_rate=sample_rate,
        target_sr=target_sr,
        max_duration=max_duration,
        apply_noise_reduction=apply_noise_reduction,
    )
    return save_wav_audio(processed, processed_sr, output_path)


def preprocess_detection_file(input_path: str | Path, output_path: str | Path) -> Path:
    """Write the one canonical preprocessing output used by training and Flask inference."""
    return preprocess_audio_file(
        input_path=input_path,
        output_path=output_path,
        target_sr=PREPROCESSING_CONFIG["target_sample_rate"],
        max_duration=PREPROCESSING_CONFIG["max_duration_seconds"],
        apply_noise_reduction=PREPROCESSING_CONFIG["apply_noise_reduction"],
    )


def preprocess_for_detection(audio_path: str | Path) -> tuple[np.ndarray, int]:
    """Return the canonical DeepShield waveform without changing the source file."""
    audio, sample_rate = load_wav_audio(audio_path)
    return preprocess_audio(
        audio=audio,
        sample_rate=sample_rate,
        target_sr=PREPROCESSING_CONFIG["target_sample_rate"],
        max_duration=PREPROCESSING_CONFIG["max_duration_seconds"],
        apply_noise_reduction=PREPROCESSING_CONFIG["apply_noise_reduction"],
    )


def preprocess_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    target_sr: int = 16_000,
    max_duration: float | None = 5.0,
    apply_noise_reduction: bool = True,
) -> list[Path]:
    """Preprocess all WAV files in a directory tree.

    Args:
        input_dir: Source directory containing WAV files.
        output_dir: Destination directory for processed WAV files.
        target_sr: Target sample rate for processed files.
        max_duration: Maximum output duration in seconds.
        apply_noise_reduction: Whether to apply lightweight spectral denoising.

    Returns:
        A list of paths to the processed files.
    """
    source = Path(input_dir)
    destination_root = Path(output_dir)
    processed_paths: list[Path] = []

    for input_path in source.rglob("*.wav"):
        relative_path = input_path.relative_to(source)
        output_path = destination_root / relative_path
        processed_paths.append(
            preprocess_audio_file(
                input_path=input_path,
                output_path=output_path,
                target_sr=target_sr,
                max_duration=max_duration,
                apply_noise_reduction=apply_noise_reduction,
            )
        )

    return processed_paths
