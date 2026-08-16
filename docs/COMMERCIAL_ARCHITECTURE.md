# DeepShield commercial multimodal foundation

The web, future mobile clients, and organization integrations share `/api/v1`. API credentials establish organization context; clients cannot select a different tenant in request data. Every tenant-owned query must include `organization_id`.

Service boundaries:

- `video_detection`: secure-media pipeline boundary; inference unavailable.
- `face_verification`: authorized 1:1 comparison boundary; inference unavailable.
- `liveness`: presentation-attack boundary; inference unavailable.
- `risk_engine`: versioned strategy with no fabricated scores or production weights.
- Existing `deepfake_detector`: preserved research audio implementation.

Commercial tables are additive: organizations, organization users, detections, module analyses, risk assessments, model versions, API credentials, and tenant audit logs. `ModuleAnalysis.module_type` represents audio, video, face-verification, or liveness detail without forcing unused confidence fields.

Before production: add CSRF protection, MFA, complete RBAC, distributed rate limits/lockouts, secret manager integration, HTTPS/HSTS, malware scanning and sandboxed media decoding, duration probing, encrypted biometric storage, deletion/retention jobs, consent records, backups, monitoring, and a production database with enforced row-level tenant controls.
