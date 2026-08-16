import csv

import numpy as np
import soundfile as sf

from scripts.prepare_asvspoof2019_la import audit, protocol_rows, report_for, write_manifest


def _write_protocol(path, rows):
    path.write_text("\n".join(" ".join(row) for row in rows) + "\n", encoding="utf-8")


def test_protocol_driven_audit_is_resumable_and_excludes_unlisted_development_audio(tmp_path):
    raw = tmp_path / "raw"
    metadata = raw / "metadata"; metadata.mkdir(parents=True)
    train_dir = raw / "original" / "ASVspoof2019_LA_train" / "flac"; train_dir.mkdir(parents=True)
    dev_dir = raw / "original" / "ASVspoof2019_LA_dev" / "flac"; dev_dir.mkdir(parents=True)
    _write_protocol(metadata / "ASVspoof2019.LA.cm.train.trn.txt", [("LA_0001", "LA_T_000001", "-", "-", "bonafide")])
    _write_protocol(metadata / "ASVspoof2019.LA.cm.dev.trl.txt", [("LA_0002", "LA_D_000001", "-", "A01", "spoof")])
    signal = np.zeros(1600, dtype=np.float32)
    sf.write(train_dir / "LA_T_000001.flac", signal, 16000, format="FLAC")
    sf.write(dev_dir / "LA_D_000001.flac", signal + .1, 16000, format="FLAC")
    sf.write(dev_dir / "not_in_protocol.flac", signal, 16000, format="FLAC")

    checksums = tmp_path / "checksums.csv"
    rows, audited = audit(raw, checksums)
    assert len(rows) == len(audited) == 2
    assert len(list(csv.DictReader(checksums.open(encoding="utf-8")))) == 2
    # A second run reuses successful checksum rows rather than appending them.
    _, second = audit(raw, checksums)
    assert {key: value["sha256"] for key, value in second.items()} == {key: value["sha256"] for key, value in audited.items()}
    report = report_for(rows, audited, raw)
    assert report["excluded_unreferenced_development_files"] == 1
    assert report["cross_split_duplicates"] == []
    manifest = write_manifest(rows, audited, raw, tmp_path / "manifest.csv")
    assert {(row["split"], row["canonical_label"]) for row in manifest} == {("train", "real"), ("validation", "fake")}
