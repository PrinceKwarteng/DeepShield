# DeepShield research state preserved

Recorded 2026-08-14 before commercial-foundation changes.

- Flask application factory with `main`, `detection`, and `admin` blueprints.
- Existing audio path: WAV upload/recording UI → validation → secure filename → preprocessing → feature extraction → joblib inference → `DetectionResult` and `AuditLog` persistence.
- Audio detector: `app/services/deepfake_detector.py`; preprocessing remains under `preprocessing/`.
- Production model target remains `model/deepfake_detector.joblib` and was not modified.
- Research candidates and reports exist under `model/candidates`, `model/experimental`, and `model/reports`.
- ASVspoof 2019 LA preparation, feature cache, manifests, SVM and Random Forest training scripts remain intact.
- Existing SQLite database remains `instance/deepshield.sqlite`; no destructive operation was performed.
- Existing admin authentication uses hashed passwords, session protection, login throttling, protected routes, and audit records.
- Existing templates, static assets, tests, uploaded media, datasets, logs, model artifacts, and research scripts were retained.

## Preservation mechanism

This copy has no Git metadata and the shell has no Git executable, so no branch was created. Commercial work is additive under new blueprints/services/tables, with an Alembic migration. The legacy audio route and legacy tables remain compatible. Create a repository snapshot/tag before deployment when Git becomes available.

## Experiment safety

Process command-line inspection was denied by the operating system. No research process was interrupted, signaled, restarted, or modified.
