"""Choose the photos for predator_photos.csv: ten more animals that attack livestock.

You don't need this to train: prepare_american.py downloads the photos. It is kept to show
how they were chosen, with the same rules as build_american_list.py (splits by camera, one
training photo per visit, photos spread over cameras). To stay under 10 GB, predator_photos.csv
differs a little from what "select" gives now: it has fewer training photos from California, and
some extra ones that were already downloaded.

    python detection/train/build_predator_list.py --root <dataset folder> select
    python detection/train/build_predator_list.py --root <dataset folder> boxes
    python detection/train/build_predator_list.py --root <dataset folder> cattle

"cattle" adds cattle from NACTI and Idaho to american_photos.csv. The fourth model still called night
cows hogs. Most hog photos come from NACTI, but no cattle did, so it may have learned the look of those
cameras instead of the animal. Most of the new photos are from 9 pm to 4 am, when it is really dark.
Run it once; build_american_list.py "boxes" then downloads them.

"select" needs these label files in labels/, all from https://lila.science/datasets :
- wsu-lynx.zip, wsu-lynx-boxes.zip (Washington) and felidae.zip (California)
- idaho-camera-traps.json.zip   Idaho Department of Fish and Game; the photos may NOT be sold
- ammonitor-camera-traps.zip    Northeast; public domain
- nacti_metadata.1.14.json.zip  five places across the USA, from the USDA
- oregon_critters.zip           Oregon
- ena24_public.json             eastern North America
(the others: CDLA-Permissive 1.0)
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_american_list import (MAYBE, SURE, UNKNOWN, add_visits, draw_boxes, make_rows, only_label, read_json, save,
                                 split_groups, whole_visits)
from prepare_american import LIST, PREDATORS
from prepare_dataset import BASE, pick

# source -> folder: the dataset's own names for the animal, then visits for training, validation, test.
# NACTI photos are about 0.5 MB and the others about 2 MB, so NACTI gives most of the training photos.
WANTED = {
    "wsu": {"wolf": (["canis lupus"], 150, 15, 40), "mountain_lion": (["puma concolor"], 250, 15, 40),
            "bear": (["ursus americanus"], 230, 15, 30), "bobcat": (["lynx rufus"], 200, 10, 30)},
    "felidae": {"mountain_lion": (["puma"], 120, 15, 40), "bobcat": (["bobcat"], 80, 10, 30),
                "fox": (["gray fox"], 80, 0, 0), "raccoon": (["raccoon"], 90, 15, 40),
                "hog": (["wild boar"], 120, 15, 30), "opossum": (["virginia opossum"], 130, 15, 50),
                "skunk": (["striped skunk"], 130, 15, 50)},
    "idaho": {"wolf": (["wolf"], 500, 30, 80), "mountain_lion": (["mountain lion"], 80, 10, 20),
              "bear": (["bear"], 60, 10, 25)},
    "ammonitor": {"bear": (["black bear"], 110, 15, 30), "bobcat": (["bobcat"], 60, 10, 20),
                  "fox": (["red fox"], 120, 15, 40), "raccoon": (["raccoon"], 90, 15, 40),
                  "dog": (["domestic dog"], 140, 15, 40)},
    "nacti": {"mountain_lion": (["puma concolor"], 250, 0, 0), "bobcat": (["lynx rufus"], 220, 0, 0),
              "fox": (["vulpes vulpes", "urocyon cinereoargenteus"], 220, 0, 0), "raccoon": (["procyon lotor"], 220, 0, 0),
              "dog": (["canis familiaris"], 260, 0, 0), "hog": (["sus scrofa"], 400, 15, 50),
              "opossum": (["didelphis virginiana"], 150, 0, 0), "skunk": (["mephitis mephitis"], 280, 0, 0)},
    "oregon": {"bear": (["black bear"], 80, 0, 0), "opossum": (["virginia opossum"], 50, 0, 0)},
    # ENA24 doesn't say which camera took a photo, so it can only be used for training.
    "ena24": {"bear": (["american black bear"], 50, 0, 0), "fox": (["red fox"], 100, 0, 0),
              "dog": (["dog"], 80, 0, 0), "opossum": (["virginia opossum"], 100, 0, 0),
              "skunk": (["striped skunk"], 80, 0, 0)},
}
MOST_PHOTOS = 3  # per validation or test visit
# source: the dataset's name for cattle, then split: (visits in the dark, other visits)
CATTLE = {"nacti": ("bos taurus", {"train": (700, 360), "val": (50, 30), "test": (90, 50)}),
          "idaho": ("cattle", {"train": (100, 60), "val": (0, 0), "test": (28, 20)})}
CATTLE_PHOTOS = 2  # per validation or test visit
CATTLE_SAMPLE = 15  # NACTI photos to check per dark one wanted: few are from the dark
FILES = {"wsu": "wsu-lynx.zip", "felidae": "felidae.zip", "idaho": "idaho-camera-traps.json.zip",
         "ammonitor": "ammonitor-camera-traps.zip", "nacti": "nacti_metadata.1.14.json.zip",
         "oregon": "oregon_critters.zip", "ena24": "ena24_public.json"}
PHOTOS = {"wsu": "wsu-lynx/", "felidae": "felidae-conservation-fund/", "idaho": "idaho-camera-traps/public/",
          "ammonitor": "ammonitor-camera-traps/", "nacti": "nacti-unzipped/", "oregon": "oregon-critters/",
          "ena24": "ena24/images/"}


def number_visits(images, longest=10):
    """For photos without a time: a run of consecutive file numbers at one camera is one visit."""
    last = {}

    def key(im):
        stem, number = re.match(r"(.*?)(\d*)\.\w+$", im["file_name"]).groups()
        return im["location"], stem, int(number or 0)

    for im in sorted(images, key=key):
        camera, stem, number = key(im)
        before, visit, size = last.get((camera, stem), (None, None, 0))
        if before is None or number - before > 1 or size >= longest:
            visit, size = im["id"], 0
        im["seq_id"] = visit
        last[camera, stem] = (number, visit, size + 1)


def visit_name(source, im):
    """As in make_rows."""
    return source + "-" + hashlib.sha1(str(im["seq_id"]).encode()).hexdigest()[:12]


def published_boxes(root, source, data):
    """image id -> [(confidence, [x, y, w, h] as fractions)], or None if boxes must be drawn."""
    if source == "wsu":
        return {im["file"]: [(d["conf"], d["bbox"]) for d in im.get("detections") or [] if d["category"] == "1"]
                for im in read_json(root / "labels" / "wsu-lynx-boxes.zip")["images"]}
    if source in ("oregon", "ena24"):
        size = {im["id"]: (im["width"], im["height"]) for im in data["images"]}
        out = defaultdict(list)
        for a in data["annotations"]:
            if "bbox" in a and a["image_id"] in size:
                out[a["image_id"]].append((1.0, [round(v / s, 4) for v, s in zip(a["bbox"], size[a["image_id"]] * 2)]))
        return out
    return None


def choose(root, source, used):
    """Rows for one source. `used`: visits already in american_photos.csv."""
    path = root / "labels" / FILES[source]
    data = read_json(path) if path.suffix == ".zip" else json.loads(path.read_text(encoding="utf-8"))
    for im in data["images"]:
        im["location"] = im.get("location", source)
    if source == "oregon":  # leave out the cameras that point at the ground, for mice
        data["images"] = [im for im in data["images"] if not im["location"].endswith("-G")]
    images = only_label(data)
    # The same seed and cameras as build_american_list.py, so WSU and Felidae get the same split.
    cameras = split_groups([im["location"] for v in images.values() for im in v], random.Random(29))
    if source == "ena24":
        cameras = {source: "train"}
    found = published_boxes(root, source, data)
    rng, rows = random.Random(29), []

    def url(im):
        return f"{BASE}/{PHOTOS[source]}" + urllib.parse.quote(im["file_name"])

    def boxes(im):
        return UNKNOWN if found is None else json.dumps([b for c, b in found.get(im["id"], []) if c >= SURE])

    for animal, (names, *wanted) in WANTED[source].items():
        folder = f"{animal}-{source}"
        mine = [im for name in names for im in images.get(name, [])]
        if source == "nacti":
            number_visits(mine)
        elif source == "ena24":
            for im in mine:
                im["seq_id"] = im["id"]
        elif source in ("felidae", "oregon"):
            add_visits(mine)
        mine = [im for im in mine if visit_name(source, im) not in used]
        for split, n in zip(("train", "val", "test"), wanted):
            pool = [im for im in mine if cameras[im["location"]] == split]
            confs = {im["id"]: [c for c, _ in found.get(im["id"], [])] for im in pool} if found is not None else None
            if split == "train":
                if confs is not None:
                    pool = [im for im in pool if max(confs[im["id"]], default=0) >= SURE
                            and not any(MAYBE < c < SURE for c in confs[im["id"]])]
                if animal == "wolf":  # scarce: use two photos per visit, one from each half
                    pool = [dict(im, seq_id=f"{im['seq_id']}#{im['frame_num'] * 2 // max(im['seq_num_frames'], 1)}")
                            for im in pool]
                chosen = pick(pool, n, rng)
            else:
                if confs is not None:
                    seen = {im["seq_id"] for im in pool if max(confs[im["id"]], default=0) >= MAYBE}
                    pool = [im for im in pool if im["seq_id"] in seen]
                chosen = whole_visits(pool, n, rng, MOST_PHOTOS)
            rows += make_rows(split, folder, chosen, url, boxes)
    for r in rows:
        r["camera"] = f"{source}-{r['camera']}"
    return rows


def is_dark(hour):
    """9 pm to 4 am: dark all year, so the camera uses infrared."""
    return hour >= 21 or hour < 4


def hour_taken(url):
    """The hour from the start of the photo file (its EXIF data), without downloading the photo."""
    request = urllib.request.Request(url, headers={"Range": "bytes=0-8191"})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            found = re.search(rb"\d{4}:\d\d:\d\d (\d\d):\d\d:\d\d", reply.read(8192))
    except OSError:
        return None
    return int(found[1]) if found else None


def more_cattle(root, source, used):
    """Cattle rows for one source, with the same cameras per split as choose()."""
    name, wanted = CATTLE[source]
    images = only_label(read_json(root / "labels" / FILES[source]))
    cameras = split_groups([im["location"] for v in images.values() for im in v], random.Random(29))
    cows, rng, rows = images[name], random.Random(29), []
    if source == "nacti":
        number_visits(cows)
    cows = [im for im in cows if visit_name(source, im) not in used]

    def url(im):
        return f"{BASE}/{PHOTOS[source]}" + urllib.parse.quote(im["file_name"])

    for split, (dark, other) in wanted.items():
        pool = [im for im in cows if cameras[im["location"]] == split]
        if source == "nacti":  # its labels have no time, so read it from a sample of the photos
            sample = pick(pool, CATTLE_SAMPLE * dark, rng)
            with ThreadPoolExecutor(max_workers=32) as threads:
                hours = dict(zip((im["id"] for im in sample), threads.map(hour_taken, map(url, sample))))
        else:
            sample = pool
            hours = {im["id"]: int(im["datetime"][11:13]) for im in pool}
        known = [im for im in sample if hours[im["id"]] is not None]
        groups = ([im for im in known if is_dark(hours[im["id"]])], dark), \
                 ([im for im in known if not is_dark(hours[im["id"]])], other)
        for group, n in groups:
            chosen = pick(group, n, rng)
            if split != "train":  # also take the next photo of each visit
                visits = {im["seq_id"] for im in chosen}
                chosen = whole_visits([im for im in pool if im["seq_id"] in visits], n, rng, CATTLE_PHOTOS)
            rows += make_rows(split, f"cattle-{source}", chosen, url, lambda im: UNKNOWN)
    for r in rows:
        r["camera"] = f"{source}-{r['camera']}"
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Choose photos of ten more predators.")
    p.add_argument("step", choices=["select", "boxes", "cattle"])
    p.add_argument("--root", required=True, help="same folder as prepare_dataset.py")
    p.add_argument("--max-gb", type=float, default=9.8, help="stop downloading after this much")
    args = p.parse_args(argv)
    root = Path(args.root)
    if args.step == "boxes":
        return draw_boxes(root, args.max_gb, root / "tools" / "md_v1000.0.0-sorrel.pt", PREDATORS)
    with open(LIST, encoding="utf-8", newline="") as f:
        livestock = list(csv.DictReader(f))
    used = {r["visit"] for r in livestock}
    if args.step == "cattle":
        for source in CATTLE:
            new = more_cattle(root, source, used)
            print(f"{source}: {dict(Counter(r['split'] for r in new))} photos", flush=True)
            livestock += new
        return save(livestock)
    rows = []
    for source in WANTED:
        new = choose(root, source, used)
        print(f"{source}: {len(new)} photos", flush=True)
        rows += new
    save(rows, PREDATORS)
    for (folder, split), n in sorted(Counter((r["folder"], r["split"]) for r in rows).items()):
        mine = [r for r in rows if (r["folder"], r["split"]) == (folder, split)]
        print(f"  {folder:26}{split:6}{n:5} photos {len({r['visit'] for r in mine}):4} visits "
              f"{len({r['camera'] for r in mine}):4} cameras")


if __name__ == "__main__":
    sys.exit(main())
