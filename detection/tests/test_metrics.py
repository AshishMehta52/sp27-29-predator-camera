"""Tests for metrics.py. Run from the repo root:  python -m unittest discover -s detection/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metrics import ImageResult, by_animal, by_group, by_visit, is_target_group, pct, score  # noqa: E402


def r(group, has_target, s):
    return ImageResult(path=f"{group}/x.jpg", group=group, has_target=has_target, score=s)


RESULTS = [
    r("coyote", True, 0.9), r("coyote", True, 0.6), r("coyote", True, 0.2), r("coyote", True, 0.0),
    r("sheep", False, 0.7), r("sheep", False, 0.1),
    r("empty", False, 0.0), r("empty", False, 0.0),
]


class MetricsTest(unittest.TestCase):
    def test_counts_at_threshold(self):
        s = score(RESULTS, 0.5)
        self.assertEqual((s.tp, s.fn, s.fp, s.tn), (2, 2, 1, 3))
        self.assertAlmostEqual(s.detection_rate, 0.5)
        self.assertAlmostEqual(s.false_alarm_rate, 0.25)
        self.assertAlmostEqual(s.precision, 2 / 3)
        self.assertAlmostEqual(s.accuracy, 5 / 8)

    def test_higher_threshold_trades_detections_for_fewer_false_alarms(self):
        s = score(RESULTS, 0.8)
        self.assertEqual((s.tp, s.fp), (1, 0))

    def test_threshold_is_inclusive(self):
        self.assertEqual(score([r("coyote", True, 0.5)], 0.5).tp, 1)

    def test_one_flagged_photo_is_enough_for_a_visit(self):
        def photo(group, name, s):
            return ImageResult(path=f"{group}/{name}.jpg", group=group, has_target=group == "coyote", score=s)
        visits = by_visit([photo("coyote", "a__0", 0.1), photo("coyote", "a__1", 0.8), photo("coyote", "b__0", 0.2),
                           photo("sheep", "a__0", 0.9), photo("sheep", "a__1", 0.0), photo("sheep", "single", 0.0)])
        s = score(visits, 0.5)
        self.assertEqual((s.tp, s.fn, s.fp, s.tn), (1, 1, 1, 1))

    def test_missing_denominators_are_none(self):
        s = score([r("sheep", False, 0.1)], 0.5)
        self.assertIsNone(s.detection_rate)
        self.assertIsNone(s.precision)
        self.assertEqual(pct(s.detection_rate), "n/a")
        self.assertEqual(pct(0.756), "75.6%")

    def test_color_and_infrared_folders_both_count_as_the_target(self):
        for group in ("coyote", "coyote-color", "coyote-infrared"):
            self.assertTrue(is_target_group(group, {"coyote"}))
        for group in ("sheep", "dog-infrared", "coyotelike"):
            self.assertFalse(is_target_group(group, {"coyote"}))
        self.assertTrue(is_target_group("mountain_lion-idaho", {"wolf", "mountain lion"}))

    def test_a_wolf_called_a_coyote_is_caught_but_not_named(self):
        def wolf(label, s):
            return ImageResult("wolf-idaho/x.jpg", "wolf-idaho", True, s, label)
        results = [wolf("wolf", 0.9), wolf("coyote", 0.8), wolf("wolf", 0.3), wolf("", 0.0),
                   ImageResult("sheep/x.jpg", "sheep", False, 0.9, "wolf")]
        self.assertEqual(by_animal(results, 0.5), {"wolf": (2, 1, 4)})

    def test_by_group(self):
        groups = by_group(RESULTS, 0.5)
        self.assertEqual(list(groups), ["coyote", "empty", "sheep"])
        self.assertEqual(groups["coyote"], (2, 4, True))
        self.assertEqual(groups["sheep"], (1, 2, False))


if __name__ == "__main__":
    unittest.main()
