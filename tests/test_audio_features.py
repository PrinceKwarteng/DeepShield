import numpy as np
import soundfile as sf

from preprocessing.audio_features import (
    extract_audio_feature_set,
    extract_audio_features,
    extract_chroma,
    extract_delta_mfcc,
    extract_feature_set,
    extract_mel_spectrogram,
    extract_mfcc,
    extract_rms_energy,
    extract_spectral_bandwidth,
    extract_spectral_centroid,
    extract_spectral_contrast,
    extract_spectral_rolloff,
    extract_zero_crossing_rate,
    flatten_feature_set,
)


def make_audio(sample_rate: int = 16_000, duration: float = 1.0) -> np.ndarray:
    times = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    tone = 0.4 * np.sin(2 * np.pi * 440 * times)
    return tone.astype(np.float32)


def assert_feature_matrix(feature: np.ndarray) -> None:
    assert isinstance(feature, np.ndarray)
    assert feature.dtype == np.float32
    assert feature.ndim == 2
    assert feature.shape[1] > 0


def test_individual_feature_extractors_return_numpy_arrays():
    sample_rate = 16_000
    audio = make_audio(sample_rate)
    mfcc = extract_mfcc(audio, sample_rate)

    features = [
        mfcc,
        extract_delta_mfcc(mfcc, order=1),
        extract_delta_mfcc(mfcc, order=2),
        extract_chroma(audio, sample_rate),
        extract_zero_crossing_rate(audio),
        extract_rms_energy(audio),
        extract_spectral_centroid(audio, sample_rate),
        extract_spectral_bandwidth(audio, sample_rate),
        extract_spectral_contrast(audio, sample_rate),
        extract_spectral_rolloff(audio, sample_rate),
        extract_mel_spectrogram(audio, sample_rate),
    ]

    for feature in features:
        assert_feature_matrix(feature)


def test_extract_feature_set_contains_requested_features():
    feature_set = extract_feature_set(make_audio(), sample_rate=16_000)

    assert set(feature_set) == {
        "mfcc",
        "delta_mfcc",
        "delta_delta_mfcc",
        "chroma",
        "zero_crossing_rate",
        "rms_energy",
        "spectral_centroid",
        "spectral_bandwidth",
        "spectral_contrast",
        "spectral_rolloff",
        "mel_spectrogram",
    }
    for feature in feature_set.values():
        assert_feature_matrix(feature)


def test_flatten_feature_set_returns_one_dimensional_vector():
    feature_set = extract_feature_set(make_audio(), sample_rate=16_000)

    flattened = flatten_feature_set(feature_set)

    assert isinstance(flattened, np.ndarray)
    assert flattened.dtype == np.float32
    assert flattened.ndim == 1
    assert flattened.size > 0


def test_file_feature_extractors_load_wav(tmp_path):
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, make_audio(), 16_000)

    feature_set = extract_audio_feature_set(audio_path)
    feature_vector = extract_audio_features(audio_path)

    assert "mfcc" in feature_set
    assert feature_vector.ndim == 1
    assert feature_vector.dtype == np.float32
