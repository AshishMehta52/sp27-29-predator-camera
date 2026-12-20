"""Tests for confirm.py. Run from the repo root:  python -m unittest discover -s detection/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from confirm import Confirmer  # noqa: E402


def feed(confirmer, frames, start=0.0, step=0.1):
    """Feed a list of per-frame detection lists; return all confirmations with their frame index."""
    out = []
    for i, detections in enumerate(frames):
        for c in confirmer.update(detections, frame=f"frame{i}", now=start + i * step):
            out.append((i, c))
    return out


class ConfirmerTest(unittest.TestCase):
    def test_confirms_after_enough_frames_in_a_row(self):
        c = Confirmer(frames_needed=3, min_confidence=0.5)
        got = feed(c, [[("coyote", 0.6)], [("coyote", 0.9)], [("coyote", 0.7)]])
        self.assertEqual(len(got), 1)
        index, conf = got[0]
        self.assertEqual(index, 2)
        self.assertEqual(conf.label, "coyote")
        self.assertAlmostEqual(conf.confidence, 0.9)
        self.assertEqual(conf.frame, "frame1")  # snapshot is the most confident frame

    def test_ignores_low_confidence(self):
        c = Confirmer(frames_needed=2, min_confidence=0.5)
        self.assertEqual(feed(c, [[("coyote", 0.4)]] * 10), [])

    def test_one_missed_frame_is_tolerated(self):
        c = Confirmer(frames_needed=3, max_misses=1)
        got = feed(c, [[("coyote", 0.8)], [], [("coyote", 0.8)], [("coyote", 0.8)]])
        self.assertEqual([i for i, _ in got], [3])

    def test_too_many_misses_reset_the_streak(self):
        c = Confirmer(frames_needed=3, max_misses=1)
        got = feed(c, [[("coyote", 0.8)], [("coyote", 0.8)], [], [], [("coyote", 0.8)]])
        self.assertEqual(got, [])

    def test_cooldown_blocks_repeat_alerts_then_allows_again(self):
        c = Confirmer(frames_needed=2, cooldown_s=5.0)
        # 0.1 s per frame: 30 frames = 3 s, still inside the 5 s cooldown -> one alert
        got = feed(c, [[("coyote", 0.8)]] * 30)
        self.assertEqual(len(got), 1)
        # Later, after the cooldown, the same animal can be confirmed again.
        got = feed(c, [[("coyote", 0.8)]] * 2, start=10.0)
        self.assertEqual(len(got), 1)

    def test_labels_are_tracked_separately(self):
        c = Confirmer(frames_needed=2)
        got = feed(c, [[("coyote", 0.8), ("deer", 0.7)], [("coyote", 0.8), ("deer", 0.7)]])
        self.assertEqual(sorted(conf.label for _, conf in got), ["coyote", "deer"])

    def test_best_confidence_per_label_within_a_frame(self):
        c = Confirmer(frames_needed=1)
        got = feed(c, [[("coyote", 0.6), ("coyote", 0.95)]])
        self.assertAlmostEqual(got[0][1].confidence, 0.95)


if __name__ == "__main__":
    unittest.main()
