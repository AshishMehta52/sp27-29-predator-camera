"""Tests for events.py. Run from the repo root:  python -m unittest discover -s detection/tests"""
import base64
import os
import sys
import unittest
import urllib.error
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from events import EventSender, build_event  # noqa: E402


class BuildEventTest(unittest.TestCase):
    def test_fields_match_event_format(self):
        when = datetime(2027, 1, 15, 2, 14, 7, tzinfo=timezone.utc)
        e = build_event("camera-01", "coyote", 0.91234, True, jpeg=b"\xff\xd8abc", when=when)
        self.assertEqual(e["deviceId"], "camera-01")
        self.assertEqual(e["timestamp"], "2027-01-15T02:14:07Z")
        self.assertEqual(e["label"], "coyote")
        self.assertEqual(e["confidence"], 0.912)
        self.assertIs(e["deterrentTriggered"], True)
        self.assertEqual(base64.b64decode(e["imageBase64"]), b"\xff\xd8abc")

    def test_no_image_field_without_snapshot(self):
        self.assertNotIn("imageBase64", build_event("camera-01", "deer", 0.7, False))


class FakeBackend:
    def __init__(self):
        self.up = True
        self.status = 201
        self.received = []

    def post(self, url, payload):
        if not self.up:
            raise urllib.error.URLError("connection refused")
        if self.status < 300:
            self.received.append(payload)
        return self.status


class EventSenderTest(unittest.TestCase):
    def setUp(self):
        self.backend = FakeBackend()
        self.now = 0.0
        self.logs = []
        self.sender = EventSender("http://localhost:8080/", post=self.backend.post,
                                  retry_after_s=10, clock=lambda: self.now, log=self.logs.append)

    def test_sends_to_api_events(self):
        self.assertEqual(self.sender.url, "http://localhost:8080/api/events")
        self.sender.send({"label": "coyote"})
        self.assertEqual(self.backend.received, [{"label": "coyote"}])
        self.assertEqual(self.sender.pending, 0)

    def test_queues_while_offline_and_sends_in_order_later(self):
        self.backend.up = False
        self.sender.send({"label": "coyote", "n": 1})
        self.sender.send({"label": "coyote", "n": 2})
        self.assertEqual(self.sender.pending, 2)

        self.backend.up = True
        self.now = 5.0
        self.sender.flush()  # too soon: waits for the retry delay
        self.assertEqual(self.backend.received, [])

        self.now = 20.0
        self.sender.flush()
        self.assertEqual([e["n"] for e in self.backend.received], [1, 2])
        self.assertEqual(self.sender.pending, 0)

    def test_rejected_event_is_dropped_not_retried(self):
        self.backend.status = 400
        self.sender.send({"label": "coyote"})
        self.assertEqual(self.sender.pending, 0)

    def test_server_error_is_retried(self):
        self.backend.status = 500
        self.sender.send({"label": "coyote"})
        self.assertEqual(self.sender.pending, 1)


if __name__ == "__main__":
    unittest.main()
