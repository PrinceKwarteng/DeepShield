# DeepShield Commercial API v1

## Audio detection

`POST /api/v1/audio/detect`

Authentication is required:

```http
X-API-Key: <organization-api-key>
```

Send `multipart/form-data` with one `audio` file. Only non-empty, decodable WAV content is supported. The configured default request limit is 32 MiB. The credential determines the organization; an `organization_id` supplied by a client is ignored and cannot change ownership.

Example request:

```bash
curl -X POST http://127.0.0.1:5000/api/v1/audio/detect \
  -H "X-API-Key: <organization-api-key>" \
  -F "audio=@sample.wav;type=audio/wav"
```

Successful inference returns HTTP 200 with a normalized scan. `modules.audio` contains `available`, `status`, `classification`, `confidence`, actual artifact metadata where present, and no invented values. The risk score remains `null` because `rules-v1` has no validated numeric scoring model.

```json
{
  "scan_id": "...",
  "organization_id": 1,
  "media_type": "audio",
  "status": "COMPLETED",
  "modules": {
    "audio": {
      "available": true,
      "status": "COMPLETED",
      "classification": "deepfake",
      "confidence": 0.97,
      "model_version": "1.0",
      "feature_schema": "deepshield-classical-v1"
    }
  },
  "risk": {"level": "HIGH", "score": null, "status": "EVALUATED", "strategy_version": "rules-v1"}
}
```

When the production artifact is absent, the validated request is recorded and HTTP 503 returns `MODEL_NOT_AVAILABLE`, with null classification, confidence, model version, and risk score.

Errors:

| Status | Meaning |
|---|---|
| 400 | Multipart `audio` field missing |
| 401 | API key missing, invalid, or inactive |
| 413 | Configured request-size limit exceeded |
| 415 | Unsupported filename extension; only WAV is accepted |
| 422 | Empty, corrupt, unreadable, or non-WAV content |
| 500 | Processing, inference, or persistence failure |
| 503 | Production audio model unavailable |

Uploaded commercial audio and its processed derivative are deleted after the request. Detection metadata remains accessible only to the owning organization through `GET /api/v1/detections` and `GET /api/v1/detections/{scan_id}`.
