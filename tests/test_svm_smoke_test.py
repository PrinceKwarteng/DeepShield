import json

import numpy as np
import soundfile as sf

from scripts.run_svm_smoke_test import run_smoke_test


def test_smoke_test_writes_explicitly_nonproduction_artifacts(tmp_path):
    train = tmp_path / "train"
    for label, offset in (("real", 0.0), ("fake", 0.15)):
        folder = train / label; folder.mkdir(parents=True)
        for index in range(5):
            audio = np.sin(np.linspace(0, 30 + index, 8000, dtype=np.float32)) * (0.2 + offset)
            sf.write(folder / f"{label}_{index}.wav", audio, 16000)
    model_path = tmp_path / "experimental" / "smoke.joblib"
    metadata_path = tmp_path / "experimental" / "smoke.json"
    metadata = run_smoke_test(train, model_path, metadata_path, per_class=5)
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert model_path.exists()
    assert saved["development_only"] is True
    assert saved["partial_dataset"] is True
    assert saved["valid_for_final_research"] is False
    assert metadata["feature_count"] == 424
    assert metadata["flask_structural_compatibility"] is True
