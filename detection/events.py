"""Build detection events and send them to the backend.

The JSON fields match docs/event-format.md. If the backend can't be reached
(farms may have no internet), events wait in a queue and are retried later, so
nothing is lost while the connection is down. The deterrent never waits on this.

Standard library only, so it runs (and is tested) anywhere.
"""
import base64
import json
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timezone
from typing import Callable, Deque, Optional


def build_event(device_id: str, label: str, confidence: float, deterrent_triggered: bool,
                jpeg: Optional[bytes] = None, when: Optional[datetime] = None) -> dict:
    """Return one event as a dict, ready to be sent as JSON."""
    when = when or datetime.now(timezone.utc)
    event = {
        "deviceId": device_id,
        "timestamp": when.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "label": label,
        "confidence": round(float(confidence), 3),
        "deterrentTriggered": bool(deterrent_triggered),
    }
    if jpeg:
        event["imageBase64"] = base64.b64encode(jpeg).decode("ascii")
    return event


def post_json(url: str, payload: dict, timeout: float = 5.0) -> int:
    """POST payload as JSON and return the HTTP status (also for 4xx/5xx).

    Raises only when the backend can't be reached at all.
    """
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as err:  # urlopen raises for 4xx/5xx; report the code instead
        return err.code


class EventSender:
    """Sends events to POST {backend}/api/events, queueing them while offline.

    post:           function(url, payload) -> status; replaceable in tests
    retry_after_s:  after a failure, wait this long before trying again
    max_queue:      oldest events are dropped beyond this, so memory stays bounded
    """

    def __init__(self, backend_url: str, post: Callable[[str, dict], int] = post_json,
                 retry_after_s: float = 30.0, max_queue: int = 200,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print):
        self.url = backend_url.rstrip("/") + "/api/events"
        self._post = post
        self._retry_after_s = retry_after_s
        self._clock = clock
        self._log = log
        self._queue: Deque[dict] = deque(maxlen=max_queue)
        self._next_try = 0.0

    @property
    def pending(self) -> int:
        return len(self._queue)

    def send(self, event: dict) -> None:
        """Queue an event and try to send everything waiting."""
        if len(self._queue) == self._queue.maxlen:
            self._log("Event queue full: dropping the oldest unsent event.")
        self._queue.append(event)
        self._next_try = 0.0  # a new event is worth an immediate attempt
        self.flush()

    def flush(self) -> None:
        """Send queued events oldest first; stop at the first failure and retry later."""
        if not self._queue or self._clock() < self._next_try:
            return
        while self._queue:
            event = self._queue[0]
            try:
                status = self._post(self.url, event)
            except (urllib.error.URLError, OSError, ValueError) as err:
                self._fail(f"Backend unreachable ({err}).")
                return
            if 200 <= status < 300:
                self._queue.popleft()
                self._log(f"Sent {event['label']} event to backend ({status}).")
            elif 400 <= status < 500:
                # The backend rejected this event (bad data); retrying won't help.
                self._queue.popleft()
                self._log(f"Backend rejected {event['label']} event ({status}); dropped it.")
            else:
                self._fail(f"Backend error {status}.")
                return

    def _fail(self, reason: str) -> None:
        self._next_try = self._clock() + self._retry_after_s
        self._log(f"{reason} {len(self._queue)} event(s) waiting; "
                  f"retrying in {self._retry_after_s:.0f} s.")
