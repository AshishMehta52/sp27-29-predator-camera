"""Decide when a detection is real.

The model looks at one frame at a time and sometimes makes mistakes on a single
frame (a shadow, a branch, a blurry dog). So we only *confirm* an animal when it
is seen above a confidence threshold in several frames in a row.

After an animal is confirmed, the same label is ignored for a cooldown period,
so one coyote walking past the camera sends one alert instead of dozens.

This file has no third-party imports, so it runs (and is tested) anywhere.
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple


@dataclass
class Confirmation:
    """An animal that passed the multi-frame check."""
    label: str
    confidence: float  # highest confidence seen during the streak
    frame: Any         # the frame with that highest confidence, used as the snapshot


@dataclass
class _Streak:
    hits: int = 0
    misses: int = 0
    best_confidence: float = 0.0
    best_frame: Any = None


class Confirmer:
    """Tracks one streak per label and reports labels that reach `frames_needed`.

    frames_needed:  frames in a row the animal must be seen in
    min_confidence: per-frame confidence a detection must reach to count
    cooldown_s:     seconds to ignore a label after confirming it
    max_misses:     frames the animal may drop out of without resetting its streak
                    (models often miss one frame while the animal is still there)
    """

    def __init__(self, frames_needed: int = 5, min_confidence: float = 0.5,
                 cooldown_s: float = 60.0, max_misses: int = 1):
        if frames_needed < 1:
            raise ValueError("frames_needed must be at least 1")
        self.frames_needed = frames_needed
        self.min_confidence = min_confidence
        self.cooldown_s = cooldown_s
        self.max_misses = max_misses
        self._streaks: Dict[str, _Streak] = {}
        self._last_confirmed: Dict[str, float] = {}

    def cooling_down(self, label: str, now: float) -> bool:
        last = self._last_confirmed.get(label)
        return last is not None and now - last < self.cooldown_s

    def update(self, detections: Iterable[Tuple[str, float]], frame: Any,
               now: float) -> List[Confirmation]:
        """Feed one frame's detections as (label, confidence) pairs.

        `now` is the time in seconds (time.monotonic() in the real script).
        Returns the labels confirmed on this frame, usually none.
        """
        # Keep the best confidence per label in this frame.
        seen: Dict[str, float] = {}
        for label, confidence in detections:
            if confidence >= self.min_confidence and confidence > seen.get(label, 0.0):
                seen[label] = confidence

        confirmed: List[Confirmation] = []
        for label, confidence in seen.items():
            if self.cooling_down(label, now):
                # Already alerted about this animal recently: don't build a new streak.
                self._streaks.pop(label, None)
                continue
            streak = self._streaks.setdefault(label, _Streak())
            streak.hits += 1
            streak.misses = 0
            if confidence > streak.best_confidence:
                streak.best_confidence = confidence
                streak.best_frame = frame
            if streak.hits >= self.frames_needed:
                confirmed.append(Confirmation(label, streak.best_confidence, streak.best_frame))
                self._last_confirmed[label] = now
                del self._streaks[label]

        # Labels not seen in this frame: allow a few misses, then reset.
        for label in list(self._streaks):
            if label not in seen:
                streak = self._streaks[label]
                streak.misses += 1
                if streak.misses > self.max_misses:
                    del self._streaks[label]

        return confirmed
