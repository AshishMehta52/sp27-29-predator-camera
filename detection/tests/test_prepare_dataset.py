"""Tests for the dataset scripts in train/. Run:  python -m unittest discover -s detection/tests"""
import csv
import os
import random
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from build_american_list import (add_visits, drop_blank_visits, keep_in_one_split, night_cattle,  # noqa: E402
                                 split_groups, whole_visits)
from build_predator_list import is_dark, more_cattle, number_visits  # noqa: E402
from prepare_american import ALL_CLASSES, LIST, PREDATORS, animal_of, data_yaml, label_text, rows_to_fetch  # noqa: E402
from prepare_dataset import CLASSES, assign_cameras, empty_images, label_images, pick, yolo_line  # noqa: E402
from prepare_livestock import livestock_images  # noqa: E402


def image(id_, camera, visit):
    return {"id": id_, "location": camera, "seq_id": visit}


class PrepareDatasetTest(unittest.TestCase):
    def test_yolo_line_uses_box_centre_as_fractions(self):
        self.assertEqual(yolo_line(0, [100, 50, 200, 100], 1000, 500),
                         "0 0.200000 0.200000 0.200000 0.200000")

    def test_yolo_line_clips_boxes_to_the_image(self):
        self.assertEqual(yolo_line(4, [-10, 0, 110, 100], 100, 100),
                         "4 0.500000 0.500000 1.000000 1.000000")

    def test_pick_takes_one_photo_per_visit(self):
        burst = [image(f"a{i}", "cam1", "visit1") for i in range(5)] + [image("b", "cam1", "visit2")]
        chosen = pick(burst, 10, random.Random(1))
        self.assertEqual(sorted(im["seq_id"] for im in chosen), ["visit1", "visit2"])

    def test_pick_takes_turns_between_cameras(self):
        busy = [image(f"x{i}", "busy", f"x{i}") for i in range(100)]
        quiet = [image(f"y{i}", "quiet", f"y{i}") for i in range(3)]
        chosen = pick(busy + quiet, 6, random.Random(1))
        self.assertEqual(Counter(im["location"] for im in chosen), {"busy": 3, "quiet": 3})

    def test_pick_is_repeatable(self):
        images = [image(f"x{i}", f"cam{i % 4}", f"v{i // 2}") for i in range(40)]
        self.assertEqual(pick(images, 9, random.Random(5)), pick(images, 9, random.Random(5)))

    def test_every_camera_is_in_exactly_one_split(self):
        split = assign_cameras(range(10), range(10, 15), random.Random(1))
        self.assertEqual(Counter(split.values()), {"train": 8, "val": 2, "test": 5})
        self.assertTrue(all(split[str(c)] == "test" for c in range(10, 15)))
        with self.assertRaises(ValueError):
            assign_cameras([1, 2], [2, 3], random.Random(1))

    def test_label_images_skips_unboxed_unused_and_mixed_labels(self):
        data = {
            "categories": [{"id": 1, "name": "coyote"}, {"id": 2, "name": "dog"},
                           {"id": 3, "name": "car"}, {"id": 4, "name": "empty"}],
            "images": [{"id": i} for i in ("coyote", "mixed", "car", "empty-with-box", "no-box")],
            "annotations": [
                {"image_id": "coyote", "category_id": 1, "bbox": [0, 0, 1, 1]},
                {"image_id": "coyote", "category_id": 1, "bbox": [2, 2, 1, 1]},
                {"image_id": "mixed", "category_id": 1, "bbox": [0, 0, 1, 1]},
                {"image_id": "mixed", "category_id": 2, "bbox": [0, 0, 1, 1]},
                {"image_id": "car", "category_id": 3, "bbox": [0, 0, 1, 1]},
                {"image_id": "empty-with-box", "category_id": 4, "bbox": [0, 0, 1, 1]},
            ],
        }
        self.assertEqual(label_images(data), {
            "coyote": ("coyote", [[0, 0, 1, 1], [2, 2, 1, 1]]),
        })

    def test_empty_images_need_the_whole_visit_confirmed_empty(self):
        data = {
            "categories": [{"id": 0, "name": "empty"}, {"id": 1, "name": "coyote"}],
            "images": [image("ok1", "c", "quiet"), image("ok2", "c", "quiet"),
                       image("gone", "c", "coyote-visit"), image("coyote", "c", "coyote-visit"),
                       image("unlabelled", "c", "unknown"), image("boxed", "c", "boxed")],
            "annotations": [{"image_id": i, "category_id": 0} for i in ("ok1", "ok2", "gone", "boxed")]
            + [{"image_id": "coyote", "category_id": 1}],
        }
        self.assertEqual([im["id"] for im in empty_images(data, skip={"boxed"})], ["ok1", "ok2"])

    def test_livestock_images_skips_other_broken_and_mixed_images(self):
        data = {
            "categories": [{"id": 1, "name": "ovis aries"}, {"id": 2, "name": "bos taurus"},
                           {"id": 3, "name": "panthera leo"}],
            "images": [image("sheep", "c", "a"), image("cow", "c", "b"), image("lion", "c", "c"),
                       image("both", "c", "d"), {**image("broken", "c", "e"), "corrupt": True}],
            "annotations": [{"image_id": i, "category_id": c} for i, c in
                            (("sheep", 1), ("cow", 2), ("lion", 3), ("both", 1), ("both", 2), ("broken", 1))],
        }
        found = {animal: [im["id"] for im in images] for animal, images in livestock_images(data).items()}
        self.assertEqual(found, {"cattle": ["cow"], "goat": [], "sheep": ["sheep"]})

    def test_american_labels_use_the_animals_number(self):
        boxes = "[[0.1, 0.2, 0.2, 0.4]]"
        self.assertEqual(label_text({"folder": "coyote-wsu", "boxes": boxes}), "0 0.20000 0.40000 0.20000 0.40000\n")
        self.assertEqual(label_text({"folder": "fox-felidae", "boxes": boxes})[:2], "1 ")
        self.assertEqual(label_text({"folder": "mountain_lion-wsu", "boxes": boxes})[:2], "9 ")
        self.assertEqual(label_text({"folder": "cattle-wsu", "boxes": boxes})[:3], "14 ")
        self.assertEqual(label_text({"folder": "sheep-inat", "boxes": ""}), "")

    def test_skip_test_leaves_out_only_the_test_photos(self):
        rows = [{"split": s} for s in ("train", "val", "test")]
        self.assertEqual([r["split"] for r in rows_to_fetch(rows, skip_test=True)], ["train", "val"])
        self.assertEqual(rows_to_fetch(rows, skip_test=False), rows)

    def test_american_training_file_lists_both_sets(self):
        text = data_yaml(["sheep-inat"])
        self.assertIn("train:\n  - images/train\n  - ../american/train\n", text)
        self.assertIn("val:\n  - images/val\n  - ../american/val/sheep-inat\nnames:\n  0: coyote\n", text)
        self.assertIn("  8: wolf\n", text)
        self.assertEqual(ALL_CLASSES[:len(CLASSES)], CLASSES)  # older label files use these numbers

    def test_photos_without_a_time_are_grouped_by_file_number(self):
        images = [{"id": n, "location": "cam", "file_name": f"cam_{n:04}.JPG"} for n in (1, 2, 3, 9, 10)]
        number_visits(images)
        self.assertEqual([im["seq_id"] for im in images], [1, 1, 1, 9, 9])

    def test_new_visit_starts_after_a_quiet_minute(self):
        times = {"a": "00:00", "b": "00:50", "c": "01:40", "d": "02:50"}
        images = [{"id": i, "location": "cam", "datetime": f"2020-01-01T10:{t}"} for i, t in times.items()]
        add_visits(images)
        self.assertEqual([im["seq_id"] for im in images], ["a", "a", "a", "d"])

    def test_whole_visits_keeps_all_photos_of_a_visit(self):
        images = [image(f"{v}{i}", f"cam{v}", v) for v in "xyz" for i in range(3)]
        chosen = whole_visits(images, 2, random.Random(1))
        self.assertEqual(sorted(Counter(im["seq_id"] for im in chosen).values()), [3, 3])

    def test_night_cattle_skips_daytime_unclear_and_used_visits(self):
        hours = {"night": 23, "day": 12, "unclear": 1, "early": 5}
        labels = {"categories": [{"id": 1, "name": "domestic cattle"}],
                  "annotations": [{"image_id": v, "category_id": 1} for v in hours],
                  "images": [{"id": v, "file_name": v + ".jpg", "location": "cam", "seq_id": v,
                              "datetime": f"2017-08-10T{h:02}:00:00"} for v, h in hours.items()]}
        boxes = {"images": [{"file": v, "detections": [{"category": "1", "bbox": [0, 0, 1, 1],
                                                        "conf": 0.3 if v == "unclear" else 0.9}]} for v in hours]}
        read = lambda path: boxes if "boxes" in path.name else labels
        with mock.patch("build_american_list.read_json", read), \
             mock.patch("build_american_list.split_groups", lambda groups, rng: {"cam": "train"}):
            rows = night_cattle(Path("."), [], 19, 6, {"train": 10})
            self.assertEqual({r["url"].split("/")[-1] for r in rows}, {"night.jpg", "early.jpg"})
            self.assertEqual(night_cattle(Path("."), rows, 19, 6, {"train": 10}), [])

    def test_more_cattle_takes_dark_photos_of_unused_visits(self):
        self.assertEqual([h for h in range(24) if is_dark(h)], [0, 1, 2, 3, 21, 22, 23])
        hours = {"night": 23, "day": 12, "evening": 20}
        data = {"categories": [{"id": 1, "name": "cattle"}],
                "annotations": [{"image_id": v, "category_id": 1} for v in hours],
                "images": [{"id": v, "file_name": v + ".jpg", "location": "7", "seq_id": v,
                            "datetime": f"2017-08-10 {h:02}:00:00"} for v, h in hours.items()]}
        with mock.patch("build_predator_list.read_json", lambda path: data), \
             mock.patch("build_predator_list.split_groups", lambda groups, rng: {"7": "train"}), \
             mock.patch.dict("build_predator_list.CATTLE", {"idaho": ("cattle", {"train": (5, 0)})}):
            rows = more_cattle(Path("."), "idaho", set())
            self.assertEqual([(r["url"].split("/")[-1], r["folder"], r["camera"]) for r in rows],
                             [("night.jpg", "cattle-idaho", "idaho-7")])
            self.assertEqual(more_cattle(Path("."), "idaho", {rows[0]["visit"]}), [])

    def test_split_groups_puts_most_cameras_in_training(self):
        n = Counter(split_groups(range(1000), random.Random(1)).values())
        self.assertAlmostEqual(n["train"], 700, delta=1)
        self.assertAlmostEqual(n["val"], 100, delta=1)
        self.assertEqual(n["test"], 200)

    def test_visits_without_a_visible_animal_are_dropped(self):
        rows = [{"visit": v, "file": f"{v}{i}"} for v in ("seen", "blank", "known") for i in range(2)]
        best = {"seen0": 0.0, "seen1": 0.4, "blank0": 0.0, "blank1": 0.1}  # "known" was not checked
        self.assertEqual({r["visit"] for r in drop_blank_visits(rows, best)}, {"seen", "known"})

    def test_a_photographer_stays_in_the_test_split(self):
        rows = [{"split": s, "camera": c} for s, c in (("train", "ann"), ("test", "ann"), ("val", "bob"), ("train", "cy"))]
        self.assertEqual([(r["split"], r["camera"]) for r in keep_in_one_split(rows)],
                         [("test", "ann"), ("val", "bob"), ("train", "cy")])

    def test_every_listed_animal_has_a_number_and_training_livestock_has_boxes(self):
        for path in (LIST, PREDATORS):
            with open(path, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    self.assertIn(animal_of(r["folder"]), ALL_CLASSES)
                    if r["split"] == "train" and animal_of(r["folder"]) in ("cattle", "sheep", "goat"):
                        self.assertNotIn(r["boxes"], ("", "[]"), r["file"])

    def test_photo_lists_never_share_a_camera_or_visit_between_splits(self):
        rows = []
        for path in (LIST, PREDATORS):
            with open(path, encoding="utf-8", newline="") as f:
                rows += csv.DictReader(f)
        for r in rows:  # the two lists write WSU and Felidae cameras differently
            r["camera"] = r["camera"].removeprefix(r["folder"].split("-")[1] + "-")
        for field in ("camera", "visit", "url"):
            splits = {}
            for r in rows:
                splits.setdefault((r["folder"].split("-")[1], r[field]), set()).add(r["split"])
            self.assertEqual([k for k, v in splits.items() if len(v) > 1], [], field)


if __name__ == "__main__":
    unittest.main()
