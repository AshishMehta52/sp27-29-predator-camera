"""Tests for labels.py. Run from the repo root:  python -m unittest discover -s detection/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from labels import DEFAULT_WATCH, NEVER_REPORT, parse_labels, watch_list  # noqa: E402


class LabelsTest(unittest.TestCase):
    def test_default_watch_has_no_livestock_pets_or_people(self):
        self.assertEqual(set(DEFAULT_WATCH) & NEVER_REPORT, set())
        self.assertIn("coyote", DEFAULT_WATCH)

    def test_livestock_the_model_can_name_is_never_reported(self):
        self.assertLessEqual({"cattle", "sheep", "goat", "dog", "cat"}, NEVER_REPORT)

    def test_livestock_and_people_are_refused_even_if_requested(self):
        allowed, refused = watch_list(["coyote", "Sheep", "dog", "person", "fox"])
        self.assertEqual(allowed, {"coyote", "fox"})
        self.assertEqual(refused, {"sheep", "dog", "person"})

    def test_parse_labels(self):
        self.assertEqual(parse_labels(" Coyote, fox ,,bear "), {"coyote", "fox", "bear"})


if __name__ == "__main__":
    unittest.main()
