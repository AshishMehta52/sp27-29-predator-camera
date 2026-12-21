"""Build our training, validation and test sets from Caltech Camera Traps.

Source: https://lila.science/datasets/caltech-camera-traps (CDLA-Permissive 1.0)
Beery, Van Horn, Perona, "Recognition in Terra Incognita", ECCV 2018.

It downloads a few thousand single images, not the full 105 GB. Run it from the
repo root with the detection venv active:

    python detection/train/prepare_dataset.py --root C:/Users/<you>/datasets/predator-camera

Keep --root outside OneDrive and outside the repo: it is a few GB of images.
It creates:

    labels/        the dataset's own label files
    yolo/          images + labels in YOLO format, and data.yaml, for training
    testset/       the test images in folders (coyote-infrared/, dog-color/, ...) for evaluate.py
    valset/        the validation images in the same layout, for choosing --conf
    manifest.csv   one row per image: split, label, light, camera, time

Running it again reuses finished images and removes ones no longer selected. Folders
you add to testset/ or valset/ yourself, such as sheep-color/, are left alone.

Four choices keep the results honest:

- Splits are by CAMERA. If one camera were in both training and test, the model
  could memorise its background and the test score would look too good.
- One photo per VISIT. Cameras take bursts, and near-identical frames add little.
- Photos are spread over cameras, so one busy camera doesn't dominate.
- Empty scenes come only from visits people labelled empty. A missing box is not
  enough: we checked, and many photos without a box do show an animal.
"""
import argparse
import csv
import json
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

BASE = "https://storage.googleapis.com/public-datasets-lila"
IMAGE_URL = BASE + "/caltech-unzipped/cct_images/"
BOXES = "caltech_bboxes_20200316.json"
SPLITS = "CaltechCameraTrapsSplits_v0.json"
IMAGE_LABELS = "caltech_camera_traps.json.zip"
LABEL_URLS = {
    BOXES: f"{BASE}/caltechcameratraps/labels/{BOXES}",
    SPLITS: f"{BASE}/caltechcameratraps/{SPLITS}",
    IMAGE_LABELS: f"{BASE}/caltechcameratraps/labels/{IMAGE_LABELS}",
}

# The order sets the class numbers in the YOLO labels. Dogs, cats, deer and rabbits
# are included so the model learns that they are NOT coyotes; labels.py makes sure
# they never become events.
CLASSES = ["coyote", "fox", "bobcat", "raccoon", "dog", "cat", "deer", "rabbit"]
FOLDER_SETS = {"val": "valset", "test": "testset"}  # splits also copied as folders for evaluate.py
EMPTY = "empty"  # scenes people confirmed have no animal in them

# Images wanted per split. Coyotes get the most, then dogs, their closest look-alike.
QUOTAS = {
    "train": {"coyote": 1500, "dog": 600, "fox": 300, "bobcat": 350, "raccoon": 350,
              "cat": 300, "deer": 300, "rabbit": 250, EMPTY: 400},
    "val": {"coyote": 200, "dog": 40, "fox": 40, "bobcat": 40, "raccoon": 40,
            "cat": 40, "deer": 40, "rabbit": 40, EMPTY: 60},
    "test": {"coyote": 400, "dog": 200, "fox": 100, "bobcat": 100, "raccoon": 100,
             "cat": 100, "deer": 100, "rabbit": 100, EMPTY: 100},
}


def yolo_line(class_id, bbox, width, height):
    """COCO box [x, y, w, h] in pixels -> 'class cx cy w h', as fractions of the image."""
    x, y, w, h = bbox
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    return (f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")


def pick(images, quota, rng):
    """Choose up to `quota` images: one per visit (seq_id), taking turns between cameras."""
    visits = defaultdict(list)
    for im in images:
        visits[(str(im["location"]), im["seq_id"])].append(im)
    cameras = defaultdict(list)
    for (camera, _), frames in sorted(visits.items()):
        cameras[camera].append(rng.choice(sorted(frames, key=lambda im: im["id"])))
    for shots in cameras.values():
        rng.shuffle(shots)
    chosen = []
    while len(chosen) < quota and any(cameras.values()):
        for camera in sorted(cameras):
            if cameras[camera] and len(chosen) < quota:
                chosen.append(cameras[camera].pop())
    return chosen


def assign_cameras(train_cameras, test_cameras, rng, val_share=0.2):
    """camera -> split. Validation cameras are held out of the official training cameras."""
    train_cameras, test_cameras = set(map(str, train_cameras)), set(map(str, test_cameras))
    if train_cameras & test_cameras:
        raise ValueError("a camera is in both the training and the test split")
    shuffled = sorted(train_cameras)
    rng.shuffle(shuffled)
    val = set(shuffled[:round(len(shuffled) * val_share)])
    out = {c: "test" for c in test_cameras}
    out.update({c: "val" if c in val else "train" for c in train_cameras})
    return out


def label_images(data):
    """image id -> (label, boxes). Skips images with no box, unused labels or mixed labels."""
    names = {c["id"]: c["name"] for c in data["categories"]}
    boxes = defaultdict(list)
    for a in data["annotations"]:
        boxes[a["image_id"]].append((names[a["category_id"]], a["bbox"]))
    out = {}
    for im in data["images"]:
        found = boxes.get(im["id"], [])
        kinds = {name for name, _ in found}
        if len(kinds) == 1 and kinds <= set(CLASSES):
            out[im["id"]] = (found[0][0], [b for _, b in found])
    return out


def empty_images(data, skip):
    """Images from visits where every frame was labelled empty. `skip`: image ids to leave out."""
    names = {c["id"]: c["name"] for c in data["categories"]}
    kinds = defaultdict(set)
    for a in data["annotations"]:
        kinds[a["image_id"]].add(names[a["category_id"]])
    busy = {im["seq_id"] for im in data["images"] if kinds.get(im["id"]) != {"empty"} or im["id"] in skip}
    return [im for im in data["images"] if im["seq_id"] not in busy]


def is_infrared(image):
    """Infrared photos have (almost) no color. Night photos taken with a white flash do."""
    small = image.convert("RGB").resize((64, 64))
    raw = small.tobytes()
    spread = [max(raw[i:i + 3]) - min(raw[i:i + 3]) for i in range(0, len(raw), 3)]
    return sum(spread) / len(spread) < 8


def fetch(url, timeout=60, tries=3):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except OSError:
            if attempt == tries - 1:
                raise


def main(argv=None):
    from PIL import Image  # installed with ultralytics; not needed by the unit tests

    p = argparse.ArgumentParser(description="Build the coyote dataset from Caltech Camera Traps.")
    p.add_argument("--root", required=True, help="output folder, outside OneDrive and the repo")
    p.add_argument("--max-gb", type=float, default=3.0, help="stop downloading after this much (default: 3)")
    p.add_argument("--max-side", type=int, default=1024, help="shrink images to this size (default: 1024)")
    p.add_argument("--seed", type=int, default=29, help="same seed = same dataset (default: 29)")
    args = p.parse_args(argv)
    root = Path(args.root)
    rng = random.Random(args.seed)

    (root / "labels").mkdir(parents=True, exist_ok=True)
    for name, url in LABEL_URLS.items():
        if not (root / "labels" / name).exists():
            print(f"Downloading {name}...")
            (root / "labels" / name).write_bytes(fetch(url))
    data = json.loads((root / "labels" / BOXES).read_text(encoding="utf-8"))
    splits = json.loads((root / "labels" / SPLITS).read_text(encoding="utf-8"))["splits"]

    camera_split = assign_cameras(splits["train"], splits["val"], rng)
    labels = label_images(data)
    with zipfile.ZipFile(root / "labels" / IMAGE_LABELS) as z:
        everything = json.loads(z.read(z.namelist()[0]))
    empties = empty_images(everything, skip={im["id"] for im in data["images"]})
    labels.update({im["id"]: (EMPTY, []) for im in empties})
    pools = defaultdict(list)
    for im in data["images"] + empties:
        if im["id"] in labels:
            pools[camera_split[str(im["location"])], labels[im["id"]][0]].append(im)
    jobs = [(split, label, im) for split, quota in QUOTAS.items() for label, n in quota.items()
            for im in pick(pools[split, label], n, rng)]
    rng.shuffle(jobs)  # so that stopping early still leaves a balanced set
    print(f"Selected {len(jobs)} images.")

    # Drop images from an earlier run that are no longer selected.
    wanted = {(split, im["id"]) for split, _, im in jobs}
    for old in list((root / "yolo").glob("*/*/*")):
        if (old.parent.name, old.stem) not in wanted:
            old.unlink()
    # Only our own folders: others in there, such as sheep-color/, were added by hand.
    for folder_set in FOLDER_SETS.values():
        for label in CLASSES + [EMPTY]:
            for light in ("color", "infrared"):
                shutil.rmtree(root / folder_set / f"{label}-{light}", ignore_errors=True)

    downloaded = [0]
    limit = args.max_gb * 1e9

    def work(job):
        split, label, im = job
        out = root / "yolo" / "images" / split / f"{im['id']}.jpg"
        if not out.exists():  # else: finished in an earlier run
            if downloaded[0] >= limit:
                return None
            try:
                raw = fetch(IMAGE_URL + im["file_name"])
                downloaded[0] += len(raw)
                img = Image.open(BytesIO(raw)).convert("RGB")
            except OSError as err:
                print(f"Skipping {im['file_name']}: {err}")
                return None
            if abs(img.width / img.height - im["width"] / im["height"]) > 0.02:
                print(f"Skipping {im['file_name']}: shape doesn't match its labels")
                return None
            img.thumbnail((args.max_side, args.max_side))
            txt = root / "yolo" / "labels" / split / f"{im['id']}.txt"
            txt.write_text("".join(
                yolo_line(CLASSES.index(label), b, im["width"], im["height"]) + "\n"
                for b in labels[im["id"]][1]), encoding="utf-8")
            tmp = out.with_suffix(".part")
            img.save(tmp, "JPEG", quality=88)
            tmp.replace(out)
        with Image.open(out) as saved:  # always judge the saved file, so reruns agree
            infrared = is_infrared(saved)
        light = "infrared" if infrared else "color"
        if split in FOLDER_SETS:
            folder = root / FOLDER_SETS[split] / f"{label}-{light}"
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out, folder / out.name)
        return [split, label, light, im["location"], im["date_captured"], im["seq_id"], out.name]

    for split in QUOTAS:
        for kind in ("images", "labels"):
            (root / "yolo" / kind / split).mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, row in enumerate(pool.map(work, jobs), 1):
            if row:
                rows.append(row)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} images, {downloaded[0] / 1e9:.2f} GB downloaded", flush=True)
    if len(rows) < len(jobs):
        print(f"Note: {len(jobs) - len(rows)} selected images are missing (errors or the --max-gb limit).")

    with open(root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "light", "camera", "captured", "visit", "file"])
        w.writerows(sorted(rows, key=lambda r: [str(v) for v in r]))
    # No 'path' entry: ultralytics then uses the folder data.yaml is in, on any computer.
    (root / "yolo" / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")

    print(f"\nDone: {len(rows)} images in {root}, {downloaded[0] / 1e9:.2f} GB downloaded.")
    print(f"{'':12}" + "".join(f"{s + ' color':>13}{s + ' infrared':>15}" for s in QUOTAS))
    for label in CLASSES + [EMPTY]:
        print(f"{label:12}" + "".join(
            f"{sum(r[:3] == [s, label, light] for r in rows):>{width}}"
            for s in QUOTAS for light, width in (("color", 13), ("infrared", 15))))


if __name__ == "__main__":
    sys.exit(main())
