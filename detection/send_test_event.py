"""Send a fake detection event to the backend, for testing.

Usage:  python detection/send_test_event.py [backend_url]
Default backend_url: http://localhost:8080
Uses only the Python standard library.
"""
import json
import sys
import urllib.request
from datetime import datetime, timezone

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"

event = {
    "deviceId": "camera-01",
    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    "label": "coyote",
    "confidence": 0.91,
    "deterrentTriggered": True,
}

req = urllib.request.Request(
    f"{base}/api/events",
    data=json.dumps(event).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    print(resp.status, json.dumps(json.loads(resp.read()), indent=2))
