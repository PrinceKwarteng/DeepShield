from pathlib import Path

import numpy as np
import soundfile as sf

from preprocessing.audio_cleaning import (
    normalize_volume,
    preprocess_audio_file,
    preprocess_directory,
    resample_audio,
    trim_clip,
)
from preprocessing.audio_io import load_wav_audio


def make_tone(sample_rate: int = 8_000, duration: float = 1.0) -> np.ndarray:
    """Create a short sine-wave tone for preprocessing tests."""
    times = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    return (0.25 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)


def test_load_wav_audio_reads_mono_waveform(tmp_path):
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, make_tone(), 8_000)

    audio, sample_rate = load_wav_audio(audio_path)

    assert sample_rate == 8_000
    assert audio.ndim == 1
    assert audio.size > 0


def test_normalize_volume_scales_peak_amplitude():
    audio = np.array([0.0, 0.2, -0.5], dtype=np.float32)

    normalized = normalize_volume(audio, target_peak=0.8)

    assert np.isclose(np.max(np.abs(normalized)), 0.8)


def test_resample_audio_changes_sample_rate_length():
    audio = make_tone(sample_rate=8_000, duration=1.0)

    resampled = resample_audio(audio, original_sr=8_000, target_sr=16_000)

    assert 15_900 <= len(resampled) <= 16_100


def test_trim_clip_limits_duration():
    audio = make_tone(sample_rate=16_000, duration=2.0)

    trimmed = trim_clip(audio, sample_rate=16_000, max_duration=0.5)

    assert len(trimmed) == 8_000


def test_preprocess_audio_file_saves_wav(tmp_path):
    input_path = tmp_path / "input.wav"
    output_path = tmp_path / "processed.wav"
    sf.write(input_path, make_tone(), 8_000)

    saved_path = preprocess_audio_file(
        input_path=input_path,
        output_path=output_path,
        max_duration=0.5,
        apply_noise_reduction=False,
    )
    processed, sample_rate = sf.read(saved_path)

    assert saved_path == output_path
    assert sample_rate == 16_000
    assert Path(saved_path).exists()
    assert processed.size <= 8_000


def test_preprocess_directory_preserves_relative_paths(tmp_path):
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    class_dir = input_dir / "real"
    class_dir.mkdir(parents=True)
    sf.write(class_dir / "sample.wav", make_tone(), 8_000)

    processed_paths = preprocess_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        max_duration=0.5,
        apply_noise_reduction=False,
    )

    assert processed_paths == [output_dir / "real" / "sample.wav"]
    assert processed_paths[0].exists()
