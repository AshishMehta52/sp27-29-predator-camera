"""Tests for train/prepare_dataset.py and prepare_livestock.py. Run:  python -m unittest discover -s detection/tests"""
import os
import random
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))
from prepare_dataset import assign_cameras, empty_images, label_images, pick, yolo_line  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
