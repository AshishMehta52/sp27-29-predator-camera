"""Measure the time from an animal appearing to the farmer's alert.

The design report grades this. It runs the real detect.py loop, but instead of a camera it
plays a dark, empty scene and then, at a moment we know, a photo of an animal. For each round
it notes when the deterrent fires, when the backend has stored the event, and when a dashboard
that asks for news every few seconds would first receive it.

Start a backend of its own, because every round adds an event to it, then:

    python detection/measure_latency.py --image coyote.jpg --model detection/models/coyote-american.pt

Not included: the camera's own delay, waking up when the motion sensors fire, and a phone's
mobile network. Measure those on the real hardware.
"""
import argparse
import contextlib
import io
import json
import random
import statistics
import sys
import threading
import time
import urllib.request

from events import EventSender, post_json
from labels import DEFAULT_WATCH

DEVICE = "latency-test"
STEPS = (("deterrent", "Deterrent fires"), ("stored", "Backend has the event"), ("dashboard", "Dashboard has the event"))


class Rounds:
    """Plays the scenes and collects the times, in seconds, of each round."""

    def __init__(self, count, empty, animal, max_pause, clock=time.perf_counter, pause=random.uniform,
                 most_frames=200, timeout=60.0):
        self.count, self.empty, self.animal, self.max_pause = count, empty, animal, max_pause
        self.clock, self.pause, self.most_frames, self.timeout = clock, pause, most_frames, timeout
        self.results = []
        self.now = {}  # the round being played

    def mark(self, step):
        """Note when a step happened first."""
        if "start" in self.now:
            self.now.setdefault(step, self.clock())

    def frames(self):
        for _ in range(self.count):
            self.now = {}
            # A random wait, so that rounds start at different moments of the dashboard's wait.
            yield from self._empty_until(self.clock() + self.pause(0, self.max_pause))
            self.now = {"start": self.clock()}
            for _ in range(self.most_frames):
                yield self.animal
                if "stored" in self.now:
                    break
            else:
                raise RuntimeError("The event was not sent. Is the animal clear, and is the backend running?")
            limit = self.clock() + self.timeout
            while "dashboard" not in self.now:
                if self.clock() > limit:
                    raise RuntimeError("The dashboard never received the event.")
                yield self.empty  # the camera keeps working meanwhile
            self.results.append({step: self.now[step] - self.now["start"] for step, _ in STEPS})

    def _empty_until(self, when):
        yield self.empty
        yield self.empty
        while self.clock() < when:
            yield self.empty


def watch_dashboard(backend, every, on_new, stop):
    """Ask for the events like the dashboard does: get them all, then wait `every` seconds."""
    known = None
    while not stop.is_set():
        with urllib.request.urlopen(backend.rstrip("/") + "/api/events", timeout=10) as reply:
            ids = {e["id"] for e in json.load(reply) if e["deviceId"] == DEVICE}
        if known is not None and ids - known:
            on_new()
        known = ids
        stop.wait(every)


def table(results):
    lines = [f"{'Seconds after the animal appears':<34}{'typical':>9}{'fastest':>9}{'slowest':>9}"]
    for step, name in STEPS:
        times = [r[step] for r in results]
        lines.append(f"{name:<34}{statistics.median(times):>9.2f}{min(times):>9.2f}{max(times):>9.2f}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Measure the time from detection to alert.")
    p.add_argument("--image", required=True, help="photo of a predator that the model recognizes")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--frames", type=int, default=5, help="frames in a row needed to confirm (default: 5)")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--dashboard-every", type=float, default=5.0,
                   help="seconds the dashboard waits between requests, POLL_MS in index.html (default: 5)")
    p.add_argument("--backend", default="http://localhost:8080")
    args = p.parse_args(argv)

    import cv2
    import detect

    animal = cv2.imread(args.image)
    if animal is None:
        sys.exit(f"Could not read image {args.image}")
    rounds = Rounds(args.rounds, animal * 0, animal, args.dashboard_every)

    def timed_post(url, event):
        status = post_json(url, event)
        if 200 <= status < 300:
            rounds.mark("stored")
        return status

    # Swap in the known scenes and a stopwatch. Everything else is detect.py as it is.
    detect.open_frames = lambda source, image_frames: rounds.frames()
    detect.trigger_deterrent = lambda label: rounds.mark("deterrent")
    detect.EventSender = lambda url: EventSender(url, post=timed_post)

    stop = threading.Event()
    dashboard = threading.Thread(target=watch_dashboard, daemon=True, args=(
        args.backend, args.dashboard_every, lambda: rounds.mark("dashboard"), stop))
    dashboard.start()
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            detect.main(["--model", args.model, "--imgsz", str(args.imgsz), "--conf", str(args.conf),
                         "--frames", str(args.frames), "--cooldown", "0", "--device-id", DEVICE,
                         "--predators", ",".join(DEFAULT_WATCH), "--backend", args.backend])
    except RuntimeError as err:
        sys.exit(f"{err}\nLast output of detect.py:\n" + "\n".join(output.getvalue().splitlines()[-5:]))
    finally:
        stop.set()
    print(f"{args.rounds} rounds, {args.model} at {args.imgsz}px, {args.frames} frames to confirm")
    print(table(rounds.results))
    print(output.getvalue().splitlines()[-1])


if __name__ == "__main__":
    main()
