"""Add American photos of predators and livestock to the coyote dataset.

Our first model learned coyotes from only 30 cameras and had never seen a farm animal.
This downloads the photos listed in american_photos.csv (coyotes and livestock) and in
predator_photos.csv (wolves, mountain lions, bears and seven more). Run prepare_dataset.py first:

    python detection/train/prepare_american.py --root C:/Users/<you>/datasets/predator-camera

It adds to the same folder:

    american/train/          training photos, each with its label file (.txt) next to it
    american/val/<folder>/   for choosing --conf
    american/test/<folder>/  for the final numbers
    yolo/data-american.yaml  the training file: the coyote dataset plus these photos

A visit is one animal passing one camera, often several photos. In val/ and test/, the file
name before "__" is the visit, so evaluate.py can also count a coyote as found when any photo
of its visit shows it. That is closest to how our camera works.

Cattle, sheep and goats are animals of their own, so the model learns to tell a cow from a
bear. They are never reported (NEVER_REPORT in labels.py). Our first predator model saw them
only as "nothing here", and called some cows bears. No camera (or iNaturalist photographer) is
in two splits.

The lists were made by build_american_list.py and build_predator_list.py, which explain the
choices. american_photos.csv also holds the photographer and license of every iNaturalist photo. Many of those licenses are
for NON-COMMERCIAL use only, and the Idaho photos may not be sold.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

from prepare_dataset import CLASSES, fetch

LIST = Path(__file__).with_name("american_photos.csv")        # coyotes and livestock
PREDATORS = Path(__file__).with_name("predator_photos.csv")   # ten more animals that attack livestock

# The first eight keep their numbers, so the older label files stay valid.
ALL_CLASSES = CLASSES + ["wolf", "mountain lion", "bear", "hog", "opossum", "skunk", "cattle", "sheep", "goat"]


def folder_of(row):
    """Where a photo goes, relative to american/."""
    return Path("train") if row["split"] == "train" else Path(row["split"]) / row["folder"]


def animal_of(folder):
    """'mountain_lion-idaho' -> 'mountain lion'"""
    return folder.split("-")[0].replace("_", " ")


def rows_to_fetch(rows, skip_test):
    """Training never uses the test photos, so they can wait until the final test."""
    return [r for r in rows if not (skip_test and r["split"] == "test")]


def label_text(row):
    """YOLO label file for a row. `boxes` holds [x, y, w, h] lists as fractions of the photo."""
    animal = ALL_CLASSES.index(animal_of(row["folder"]))
    return "".join(f"{animal} {x + w / 2:.5f} {y + h / 2:.5f} {w:.5f} {h:.5f}\n"
                   for x, y, w, h in json.loads(row["boxes"] or "[]"))


def data_yaml(val_folders):
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(ALL_CLASSES))
    val = "".join(f"  - ../american/val/{f}\n" for f in val_folders)
    return f"train:\n  - images/train\n  - ../american/train\nval:\n  - images/val\n{val}names:\n{names}"


def download(rows, root, max_gb):
    """Download missing photos. Returns the rows that are on disk afterwards."""
    from PIL import Image  # installed with ultralytics; not needed by the unit tests

    downloaded, failed = [0], []

    def work(row):
        out = root / "american" / folder_of(row) / row["file"]
        if not out.exists():
            if downloaded[0] >= max_gb * 1e9:
                return None
            try:
                raw = fetch(row["url"])
                downloaded[0] += len(raw)
                img = Image.open(BytesIO(raw)).convert("RGB")
            except OSError as err:
                failed.append(f"{row['url']}: {err}")
                return None
            img.thumbnail((1024, 1024))
            tmp = out.with_suffix(".part")
            img.save(tmp, "JPEG", quality=88)
            tmp.replace(out)
        return row

    for folder in {folder_of(r) for r in rows}:
        (root / "american" / folder).mkdir(parents=True, exist_ok=True)
    done = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        for i, row in enumerate(pool.map(work, rows), 1):
            if row:
                done.append(row)
            if i % 1000 == 0:
                print(f"  {i}/{len(rows)} photos, {downloaded[0] / 1e9:.2f} GB downloaded", flush=True)
    print(f"{len(done)} of {len(rows)} photos ready, {downloaded[0] / 1e9:.2f} GB downloaded."
          + (f" Example of a failure: {failed[0]}" if failed else ""))
    return done


def main(argv=None):
    p = argparse.ArgumentParser(description="Add American photos of predators and livestock.")
    p.add_argument("--root", required=True, help="same folder as prepare_dataset.py")
    p.add_argument("--max-gb", type=float, default=18, help="stop downloading after this much (default: 18)")
    p.add_argument("--skip-test", action="store_true",
                   help="leave out the test photos for now; run again without this before the final test")
    args = p.parse_args(argv)
    root = Path(args.root)
    if not (root / "yolo" / "data.yaml").exists():
        sys.exit(f"No coyote dataset in {root}. Run prepare_dataset.py first.")
    rows = []
    for path in (LIST, PREDATORS):
        with open(path, encoding="utf-8", newline="") as f:
            rows += csv.DictReader(f)

    fetching = rows_to_fetch(rows, args.skip_test)
    done = download(fetching, root, args.max_gb)
    if len(done) < 0.9 * len(fetching):
        sys.exit("More than 10% of the photos are missing. Run this again before training.")

    # Remove photos from an older list, then write the label files.
    wanted = {root / "american" / folder_of(r) / r["file"] for r in rows}
    for old in (root / "american").rglob("*.jpg"):
        if old not in wanted:
            old.unlink()
            old.with_suffix(".txt").unlink(missing_ok=True)
    for r in done:
        if r["split"] != "test":
            (root / "american" / folder_of(r) / r["file"]).with_suffix(".txt").write_text(label_text(r))

    # coyote-caltech is left out: those photos are already in yolo/images/val.
    val = sorted({r["folder"] for r in rows if r["split"] == "val"} - {"coyote-caltech"})
    (root / "yolo" / "data-american.yaml").write_text(data_yaml(val), encoding="utf-8")

    print(f"\n{'photos (visits)':24}" + "".join(f"{s:>14}" for s in ("train", "val", "test")))
    for folder in sorted({r["folder"] for r in done}):
        cells = []
        for split in ("train", "val", "test"):
            mine = [r for r in done if r["folder"] == folder and r["split"] == split]
            cells.append(f"{len(mine)} ({len({r['visit'] for r in mine})})")
        print(f"{folder:24}" + "".join(f"{c:>14}" for c in cells))


if __name__ == "__main__":
    main()
