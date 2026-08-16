from pathlib import Path

import soundfile as sf


def is_allowed_audio_file(filename: str, allowed_extensions: set[str]) -> bool:
    suffix = Path(filename).suffix.lower().lstrip(".")
    return bool(suffix) and suffix in allowed_extensions


def has_allowed_extension(filename: str, allowed_extensions: set[str]) -> bool:
    suffix = Path(filename).suffix.lower().lstrip(".")
    return bool(suffix) and suffix in allowed_extensions


def has_mp4_signature(header: bytes) -> bool:
    """Conservative MP4 container check; a decoder must validate content later."""
    return len(header) >= 12 and header[4:8] == b"ftyp"


class InvalidWavError(ValueError):
    pass


def validate_wav_content(path: str | Path) -> None:
    """Validate a non-empty, decodable RIFF/WAVE file before preprocessing."""
    source = Path(path)
    if not source.exists() or source.stat().st_size == 0:
        raise InvalidWavError("Audio file is empty.")
    with source.open("rb") as stream:
        header = stream.read(12)
    if len(header) < 12 or header[:4] not in (b"RIFF", b"RF64") or header[8:12] != b"WAVE":
        raise InvalidWavError("Audio content is not a WAV container.")
    try:
        info = sf.info(str(source))
    except (RuntimeError, TypeError, ValueError) as exc:
        raise InvalidWavError("Audio file is unreadable or corrupt.") from exc
    if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
        raise InvalidWavError("Audio file contains no decodable samples.")
