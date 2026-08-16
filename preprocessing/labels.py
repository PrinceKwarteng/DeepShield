"""Canonical labels shared by dataset preparation, training, and inference."""

REAL_ALIASES = frozenset({"real", "bonafide", "bona-fide", "human", "genuine", "authentic"})
FAKE_ALIASES = frozenset({"fake", "spoof", "spoofed", "deepfake", "synthetic", "generated"})


def normalize_dataset_label(value: object) -> str | None:
    normalized = str(value).strip().lower().replace("_", "-")
    if normalized in REAL_ALIASES:
        return "real"
    if normalized in FAKE_ALIASES:
        return "fake"
    return None


def normalize_prediction_label(value: object) -> str:
    normalized = str(value).strip().lower().replace("_", "-")
    canonical = normalize_dataset_label(normalized)
    if canonical == "fake" or normalized == "1":
        return "deepfake"
    if canonical == "real" or normalized == "0":
        return "real"
    return normalized.replace("-", "_")
