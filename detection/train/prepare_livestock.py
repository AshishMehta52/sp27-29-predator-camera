"""Download livestock photos, to check that the model doesn't call them coyotes.

The coyote dataset (prepare_dataset.py) has no farm animals. This adds trail-camera
photos of cattle, goats and sheep from WCS Camera Traps, sorted for evaluate.py:

    python detection/train/prepare_livestock.py --root C:/Users/<you>/datasets/predator-camera
    python detection/evaluate.py C:/Users/<you>/datasets/predator-camera/livestock --model detection/models/coyote.pt

As in the coyote dataset, we take one photo per visit and spread them over cameras.
They go in their own livestock/ folder, not in testset/, so that test results from
before and after stay comparable.

Limits: almost all of these photos were taken by day, so they say little about
livestock at night. Some black-and-white ones are daytime photos too, which is why
they are not split into color and infrared. Use them for testing only.

    livestock/cattle/, goat/, sheep/   the photos
    livestock.csv                      one row per photo: animal, country, camera, time

Source: Wildlife Conservation Society, https://lila.science/datasets/wcscameratraps,
license CDLA-Permissive 1.0. Nearly all of these animals were photographed in Kenya.
"""
import argparse
import csv
import json
import random
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from prepare_dataset import BASE, fetch, pick

LABELS = "wcs_camera_traps.json.zip"
IMAGE_URL = BASE + "/wcs-unzipped/"
ANIMALS = {"bos taurus": "cattle", "capra aegagrus": "goat", "ovis aries": "sheep"}


def livestock_images(data):
    """animal -> its images. Skips broken files and images with more than one label."""
    names = {c["id"]: c["name"] for c in data["categories"]}
    kinds = defaultdict(set)
    for a in data["annotations"]:
        kinds[a["image_id"]].add(names[a["category_id"]])
    out = {animal: [] for animal in ANIMALS.values()}
    for im in data["images"]:
        found = kinds.get(im["id"], set())
        if len(found) == 1 and found <= set(ANIMALS) and not im.get("corrupt"):
            out[ANIMALS[next(iter(found))]].append(im)
    return out


def main(argv=None):
    from PIL import Image  # installed with ultralytics; not needed by the unit tests

    p = argparse.ArgumentParser(description="Download livestock photos for false-alarm testing.")
    p.add_argument("--root", required=True, help="same folder as prepare_dataset.py")
    p.add_argument("--per-animal", type=int, default=200, help="photos per animal (default: 200)")
    p.add_argument("--max-gb", type=float, default=1.0, help="stop downloading after this much (default: 1)")
    p.add_argument("--seed", type=int, default=29, help="same seed = same photos (default: 29)")
    args = p.parse_args(argv)
    root = Path(args.root)
    rng = random.Random(args.seed)

    labels = root / "labels" / LABELS
    if not labels.exists():
        print(f"Downloading {LABELS} (45 MB)...")
        labels.parent.mkdir(parents=True, exist_ok=True)
        labels.write_bytes(fetch(f"{BASE}/wcs/{LABELS}"))
    with zipfile.ZipFile(labels) as z:
        data = json.loads(z.read(z.namelist()[0]))
    jobs = [(animal, im) for animal, images in livestock_images(data).items()
            for im in pick(images, args.per_animal, rng)]
    rng.shuffle(jobs)  # so that stopping early still leaves a balanced set
    print(f"Selected {len(jobs)} photos.")

    # Finished photos are reused; ones no longer selected are removed.
    wanted = {(animal, im["id"]) for animal, im in jobs}
    for animal in ANIMALS.values():
        folder = root / "livestock" / animal
        folder.mkdir(parents=True, exist_ok=True)
        for old in list(folder.glob("*.jpg")):
            if (animal, old.stem) not in wanted:
                old.unlink()
    downloaded = [0]
    missing = []

    def work(job):
        animal, im = job
        out = root / "livestock" / animal / f"{im['id']}.jpg"
        if not out.exists():
            if downloaded[0] >= args.max_gb * 1e9:
                return None
            try:
                raw = fetch(IMAGE_URL + im["file_name"])
                downloaded[0] += len(raw)
                img = Image.open(BytesIO(raw)).convert("RGB")
            except OSError as err:
                missing.append(f"{im['file_name']}: {err}")
                return None
            img.thumbnail((1024, 1024))
            tmp = out.with_suffix(".part")
            img.save(tmp, "JPEG", quality=88)
            tmp.replace(out)
        return [animal, im["country_code"], im["location"], im["datetime"], im["seq_id"], out.name]

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = [row for row in pool.map(work, jobs) if row]
    if len(rows) < len(jobs):
        print(f"Note: {len(jobs) - len(rows)} selected photos are missing. Some are listed but no longer "
              f"on the server; --max-gb can also stop the download." + (f" Example: {missing[0]}" if missing else ""))
    if len(rows) < len(jobs) / 2:
        sys.exit("Most photos could not be downloaded, so the results would not mean much.")

    with open(root / "livestock.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["animal", "country", "camera", "captured", "visit", "file"])
        w.writerows(sorted(rows, key=lambda r: [str(v) for v in r]))

    print(f"\nDone: {len(rows)} photos in {root / 'livestock'}, {downloaded[0] / 1e9:.2f} GB downloaded.")
    for animal in ANIMALS.values():
        mine = [r for r in rows if r[0] == animal]
        print(f"  {animal:7} {len(mine):>4} photos from {len({r[2] for r in mine})} cameras")


if __name__ == "__main__":
    sys.exit(main())
