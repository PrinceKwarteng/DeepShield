from pathlib import Path

import librosa
import numpy as np

from preprocessing.audio_io import load_wav_audio
from preprocessing.audio_cleaning import preprocess_for_detection

FEATURE_SCHEMA_VERSION = "deepshield-classical-v1"
FEATURE_ORDER = (
    "mfcc", "delta_mfcc", "delta_delta_mfcc", "chroma", "zero_crossing_rate",
    "rms_energy", "spectral_centroid", "spectral_bandwidth", "spectral_contrast",
    "spectral_rolloff", "mel_spectrogram",
)


def get_feature_schema_names() -> list[str]:
    """Return the stable v1 names without depending on a dataset sample."""
    bins = {"mfcc": 20, "delta_mfcc": 20, "delta_delta_mfcc": 20, "chroma": 12,
            "zero_crossing_rate": 1, "rms_energy": 1, "spectral_centroid": 1,
            "spectral_bandwidth": 1, "spectral_contrast": 7, "spectral_rolloff": 1,
            "mel_spectrogram": 128}
    return [f"{name}_{index}_{stat}" for name in FEATURE_ORDER for index in range(bins[name]) for stat in ("mean", "std")]


def extract_mfcc(
    audio: np.ndarray,
    sample_rate: int,
    n_mfcc: int = 20,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract Mel-frequency cepstral coefficients from an audio waveform.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        n_mfcc: Number of MFCC coefficients to return.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(n_mfcc, frames)`.
    """
    return librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_delta_mfcc(mfcc: np.ndarray, order: int = 1) -> np.ndarray:
    """Extract temporal derivatives from MFCC features.

    Args:
        mfcc: MFCC feature matrix with shape `(coefficients, frames)`.
        order: Derivative order. Use `1` for delta and `2` for delta-delta.

    Returns:
        A NumPy array with the same shape as the MFCC input.
    """
    return librosa.feature.delta(mfcc, order=order).astype(np.float32)


def extract_chroma(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract chroma features that summarize pitch-class energy.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(12, frames)`.
    """
    return librosa.feature.chroma_stft(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_zero_crossing_rate(
    audio: np.ndarray,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract the zero crossing rate from an audio waveform.

    Args:
        audio: Mono audio waveform.
        frame_length: Number of samples per analysis frame.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(1, frames)`.
    """
    return librosa.feature.zero_crossing_rate(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_rms_energy(
    audio: np.ndarray,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract root mean square energy from an audio waveform.

    Args:
        audio: Mono audio waveform.
        frame_length: Number of samples per analysis frame.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(1, frames)`.
    """
    return librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_spectral_centroid(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract spectral centroid values from an audio waveform.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(1, frames)`.
    """
    return librosa.feature.spectral_centroid(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_spectral_bandwidth(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract spectral bandwidth values from an audio waveform.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(1, frames)`.
    """
    return librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_spectral_contrast(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract spectral contrast features from an audio waveform.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(frequency_bands, frames)`.
    """
    return librosa.feature.spectral_contrast(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_spectral_rolloff(
    audio: np.ndarray,
    sample_rate: int,
    roll_percent: float = 0.85,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Extract spectral roll-off values from an audio waveform.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        roll_percent: Energy percentage below the roll-off frequency.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.

    Returns:
        A NumPy array with shape `(1, frames)`.
    """
    return librosa.feature.spectral_rolloff(
        y=audio,
        sr=sample_rate,
        roll_percent=roll_percent,
        n_fft=n_fft,
        hop_length=hop_length,
    ).astype(np.float32)


def extract_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    as_db: bool = True,
) -> np.ndarray:
    """Extract a Mel spectrogram from an audio waveform.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        n_mels: Number of Mel bands.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.
        as_db: Whether to convert power values into decibels.

    Returns:
        A NumPy array with shape `(n_mels, frames)`.
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    if as_db:
        mel = librosa.power_to_db(mel, ref=np.max)
    return mel.astype(np.float32)


def extract_feature_set(
    audio: np.ndarray,
    sample_rate: int,
    n_mfcc: int = 20,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> dict[str, np.ndarray]:
    """Extract all DeepShield audio features from a waveform.

    Args:
        audio: Mono audio waveform.
        sample_rate: Audio sample rate.
        n_mfcc: Number of MFCC coefficients.
        n_mels: Number of Mel spectrogram bands.
        n_fft: FFT window size.
        hop_length: Number of samples between analysis frames.

    Returns:
        A dictionary mapping feature names to NumPy arrays.
    """
    mfcc = extract_mfcc(audio, sample_rate, n_mfcc, n_fft, hop_length)
    delta_mfcc = extract_delta_mfcc(mfcc, order=1)
    delta_delta_mfcc = extract_delta_mfcc(mfcc, order=2)

    extracted = {
        "mfcc": mfcc,
        "delta_mfcc": delta_mfcc,
        "delta_delta_mfcc": delta_delta_mfcc,
        "chroma": extract_chroma(audio, sample_rate, n_fft, hop_length),
        "zero_crossing_rate": extract_zero_crossing_rate(audio, hop_length=hop_length),
        "rms_energy": extract_rms_energy(audio, hop_length=hop_length),
        "spectral_centroid": extract_spectral_centroid(
            audio, sample_rate, n_fft, hop_length
        ),
        "spectral_bandwidth": extract_spectral_bandwidth(
            audio, sample_rate, n_fft, hop_length
        ),
        "spectral_contrast": extract_spectral_contrast(
            audio, sample_rate, n_fft, hop_length
        ),
        "spectral_rolloff": extract_spectral_rolloff(
            audio, sample_rate, n_fft=n_fft, hop_length=hop_length
        ),
        "mel_spectrogram": extract_mel_spectrogram(
            audio, sample_rate, n_mels, n_fft, hop_length
        ),
    }
    return {name: extracted[name] for name in FEATURE_ORDER}


def summarize_feature_matrix(feature: np.ndarray) -> np.ndarray:
    """Convert a time-series feature matrix into mean and standard deviation values.

    Args:
        feature: Feature matrix with shape `(feature_bins, frames)`.

    Returns:
        A one-dimensional NumPy array containing per-bin means followed by
        per-bin standard deviations.
    """
    if feature.ndim == 1:
        feature = feature.reshape(1, -1)
    return np.concatenate([feature.mean(axis=1), feature.std(axis=1)]).astype(np.float32)


def flatten_feature_set(feature_set: dict[str, np.ndarray]) -> np.ndarray:
    """Flatten a feature dictionary into a fixed-length model vector.

    Args:
        feature_set: Dictionary returned by `extract_feature_set`.

    Returns:
        A one-dimensional NumPy feature vector suitable for classical ML models.
    """
    flattened = [summarize_feature_matrix(feature) for feature in feature_set.values()]
    return np.concatenate(flattened).astype(np.float32)


def get_feature_vector_names(feature_set: dict[str, np.ndarray]) -> list[str]:
    """Create column names that match the flattened feature vector.

    Args:
        feature_set: Dictionary returned by `extract_feature_set`.

    Returns:
        A list of feature names in the same order as `flatten_feature_set`.
    """
    names: list[str] = []
    for feature_name, feature in feature_set.items():
        if feature.ndim == 1:
            feature = feature.reshape(1, -1)
        for index in range(feature.shape[0]):
            names.append(f"{feature_name}_{index}_mean")
        for index in range(feature.shape[0]):
            names.append(f"{feature_name}_{index}_std")
    return names


def get_audio_feature_vector_names(
    audio_path: str | Path,
    sample_rate: int = 16_000,
) -> list[str]:
    """Load a WAV file and return names for its flattened feature vector.

    Args:
        audio_path: Path to the WAV file.
        sample_rate: Sample rate used when loading and resampling the audio.

    Returns:
        Feature names matching `extract_audio_features`.
    """
    feature_set = extract_audio_feature_set(audio_path, sample_rate)
    return get_feature_vector_names(feature_set)


def extract_audio_feature_set(
    audio_path: str | Path,
    sample_rate: int = 16_000,
) -> dict[str, np.ndarray]:
    """Load a WAV file and extract all supported DeepShield features.

    Args:
        audio_path: Path to the WAV file.
        sample_rate: Sample rate used when loading and resampling the audio.

    Returns:
        A dictionary mapping feature names to NumPy arrays.
    """
    audio, sr = load_wav_audio(audio_path, sample_rate=sample_rate)
    return extract_feature_set(audio, sr)


def extract_audio_features(audio_path: str | Path, sample_rate: int = 16_000) -> np.ndarray:
    """Extract a fixed-length feature vector from a WAV file.

    Args:
        audio_path: Path to the WAV file.
        sample_rate: Sample rate used when loading and resampling the audio.

    Returns:
        A one-dimensional NumPy array containing summarized MFCC, delta MFCC,
        delta-delta MFCC, chroma, zero-crossing rate, RMS energy, spectral
        centroid, spectral bandwidth, spectral contrast, spectral roll-off, and
        Mel spectrogram features.
    """
    feature_set = extract_audio_feature_set(audio_path, sample_rate)
    return flatten_feature_set(feature_set)


def extract_detection_features(audio_path: str | Path) -> np.ndarray:
    """Extract features after the same source-preserving preprocessing used in production."""
    audio, sample_rate = preprocess_for_detection(audio_path)
    return flatten_feature_set(extract_feature_set(audio, sample_rate))
