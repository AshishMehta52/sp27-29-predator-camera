# Detection event format

When the Pi confirms a detection, it sends an HTTP `POST` to the backend:

```
POST http://<backend-host>:8080/api/events
Content-Type: application/json
```

```json
{
  "deviceId": "camera-01",
  "timestamp": "2027-01-15T02:14:07Z",
  "label": "coyote",
  "confidence": 0.91,
  "deterrentTriggered": true,
  "imageBase64": "<optional JPEG, base64-encoded>"
}
```

| Field | Type | Required | Meaning |
|---|---|---|---|
| `deviceId` | string | yes | Which camera sent it |
| `timestamp` | ISO-8601 string (UTC) | yes | When the detection was confirmed |
| `label` | string | yes | What was detected, e.g. `coyote` |
| `confidence` | number 0 to 1 | yes | Model confidence |
| `deterrentTriggered` | boolean | yes | Whether the sound and strobe went off |
| `imageBase64` | string | no | Snapshot, base64 JPEG |

The backend replies `201 Created` with the stored event, which adds:

- `id`: number assigned by the backend
- `description`: short text such as "Coyote detected by camera-01 at 2:14 AM (91% confidence)"

`GET /api/events` returns all events, newest first.
