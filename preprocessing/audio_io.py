from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_wav_audio(audio_path: str | Path, sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Load a WAV audio file as a mono floating-point waveform.

    Args:
        audio_path: Path to the WAV file.
        sample_rate: Optional target sample rate. When omitted, the original
            sample rate is preserved.

    Returns:
        A tuple containing the mono audio waveform and its sample rate.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the input file is not a WAV file.
    """
    path = Path(audio_path)
    validate_wav_path(path)
    audio, sr = librosa.load(path, sr=sample_rate, mono=True)
    return audio.astype(np.float32), int(sr)


def load_audio(audio_path: str | Path, sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Load a supported local audio file as a mono floating-point waveform.

    This is deliberately separate from :func:`load_wav_audio`: browser and
    Flask uploads remain WAV-only, while offline dataset preparation may read
    source FLAC without changing it.
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    audio, sr = librosa.load(path, sr=sample_rate, mono=True)
    return audio.astype(np.float32), int(sr)


def save_wav_audio(audio: np.ndarray, sample_rate: int, output_path: str | Path) -> Path:
    """Save a mono waveform as a WAV file.

    Args:
        audio: Audio waveform to save.
        sample_rate: Sample rate for the saved WAV file.
        output_path: Destination path for the processed WAV file.

    Returns:
        The resolved destination path.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, audio.astype(np.float32), sample_rate, subtype="PCM_16")
    return destination


def validate_wav_path(audio_path: str | Path) -> None:
    """Validate that a path points to an existing WAV file.

    Args:
        audio_path: Path to validate.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path does not have a `.wav` extension.
    """
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    if path.suffix.lower() != ".wav":
        raise ValueError(f"Expected a WAV file, received: {path.suffix}")
