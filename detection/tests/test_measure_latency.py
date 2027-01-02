"""Tests for measure_latency.py. Run:  python -m unittest discover -s detection/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from measure_latency import Rounds, table  # noqa: E402


class RoundsTest(unittest.TestCase):
    def setUp(self):
        self.time = 0.0

    def rounds(self, count=1, **kwargs):
        return Rounds(count, "empty", "animal", 5, clock=lambda: self.time, pause=lambda low, high: 3, **kwargs)

    def play(self, rounds, needed=5, wait=4):
        """A camera at 10 frames per second that confirms after `needed` frames."""
        seen, scenes, stored = 0, [], None
        for frame in rounds.frames():
            scenes.append(frame)
            self.time += 0.1
            seen = seen + 1 if frame == "animal" else 0
            if seen == needed:
                rounds.mark("deterrent")
                self.time += 0.2
                rounds.mark("stored")
                stored = self.time
            if stored is not None and self.time >= stored + wait:
                rounds.mark("dashboard")
                stored = None
        return scenes

    def test_times_start_when_the_animal_appears(self):
        rounds = self.rounds(count=2)
        scenes = self.play(rounds)
        self.assertEqual(len(rounds.results), 2)
        for result in rounds.results:
            self.assertAlmostEqual(result["deterrent"], 0.5)
            self.assertAlmostEqual(result["stored"], 0.7)
            self.assertAlmostEqual(result["dashboard"], 4.7, delta=0.11)
        self.assertEqual(scenes.count("animal"), 10)  # the animal leaves once the event is sent

    def test_an_animal_that_is_never_confirmed_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.play(self.rounds(most_frames=20), needed=99)

    def test_a_dashboard_that_never_gets_the_event_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.play(self.rounds(timeout=10), wait=999)

    def test_table_shows_typical_fastest_and_slowest(self):
        text = table([{"deterrent": t, "stored": t + 1, "dashboard": t + 2} for t in (1, 2, 6)])
        self.assertEqual(text.splitlines()[1].split(), ["Deterrent", "fires", "2.00", "1.00", "6.00"])


if __name__ == "__main__":
    unittest.main()
