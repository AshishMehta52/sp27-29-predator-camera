"""Choose the photos for american_photos.csv. You don't need this to train.

It is kept to show how the photos were chosen. prepare_american.py downloads them.

    python detection/train/build_american_list.py --root <dataset folder> select
    python detection/train/build_american_list.py --root <dataset folder> boxes
    python detection/train/build_american_list.py --root <dataset folder> night

"select" picks the photos and needs wsu-lynx.zip, wsu-lynx-boxes.zip and felidae.zip in
labels/ (links below). "boxes" downloads them and draws the missing boxes with MegaDetector,
an animal finder that says WHERE an animal is; the species comes from the dataset's own label.
"night" adds more Washington cattle, because the third model called cows hogs at night. The first
round took photos from 7 pm to 6 am, but summer evenings are still light there and only a third were
infrared. So a second round took photos from 9 pm to 4 am. Run it once, on a fresh "select" list.

Rules, as in prepare_dataset.py: splits are by camera, training gets one photo per visit, and
photos are spread over cameras. Validation and test get every photo of a visit.

Sources (all photographed in the USA):
- Caltech Camera Traps, Southwest: https://lila.science/datasets/caltech-camera-traps
- WSU Lynx, Washington: https://lila.science/datasets/wsu-lynx
- Felidae Conservation Fund, California: https://lila.science/datasets/felidae-conservation-fund
  (these three: CDLA-Permissive 1.0)
- iNaturalist, sheep and goats anywhere in the USA: https://www.inaturalist.org
  (CC0, CC-BY or CC-BY-NC, per photo). People took these, not trail cameras.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
import urllib.parse
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from prepare_american import LIST, download, folder_of
from prepare_dataset import BASE, BOXES, IMAGE_LABELS, IMAGE_URL, SPLITS, assign_cameras, fetch, label_images, pick

FIELDS = ["split", "folder", "visit", "file", "camera", "url", "boxes", "credit"]
UNKNOWN = "?"      # boxes still to be drawn
SURE = 0.5         # a box counts above this MegaDetector confidence
MAYBE = 0.15       # training photos with a box between MAYBE and SURE are skipped: unclear
MAX_FRAMES = 4     # photos per validation or test visit

# folder: visits wanted for training, validation, test
WSU = {"coyote-wsu": ("canis latrans", 750, 30, 90), "cattle-wsu": ("domestic cattle", 350, 15, 50)}
FELIDAE = {"coyote-felidae": ("coyote", 700, 25, 60), "fox-felidae": ("gray fox", 180, 15, 40),
           "cattle-felidae": ("cattle", 80, 5, 15)}
INAT = {"sheep-inat": ("Ovis aries", 550, 50, 100), "goat-inat": ("Capra hircus", 550, 50, 100)}
CALTECH_EXTRA = 200  # few: the visits left over come from only 2 cameras
NIGHT_COWS = 200
# "night": from hour, to hour, visits wanted
NIGHT_ROUNDS = [(19, 6, {"train": 500, "val": 60}), (21, 4, {"train": 450, "val": 40})]


def split_groups(groups, rng, test=0.2, val=0.1):
    """group (camera or photographer) -> split."""
    groups = sorted(set(groups))
    rng.shuffle(groups)
    n = len(groups)
    return {g: "test" if i < test * n else "val" if i < (test + val) * n else "train" for i, g in enumerate(groups)}


def add_visits(images, gap_s=60):
    """Give images without a seq_id one: a new visit starts after `gap_s` quiet seconds."""
    last = {}
    for im in sorted(images, key=lambda im: (im["location"], im["datetime"], im["id"])):
        t = datetime.fromisoformat(im["datetime"])
        when, visit = last.get(im["location"], (None, None))
        if when is None or (t - when).total_seconds() > gap_s:
            visit = im["id"]
        im["seq_id"] = visit
        last[im["location"]] = (t, visit)


def make_rows(split, folder, images, url, boxes):
    """One row per photo. The file name is <source>-<visit>__<number>.jpg."""
    counts, rows = defaultdict(int), []
    for im in images:
        visit = folder.split("-")[1] + "-" + hashlib.sha1(str(im["seq_id"]).encode()).hexdigest()[:12]
        rows.append(dict(split=split, folder=folder, visit=visit, file=f"{visit}__{counts[visit]}.jpg",
                         camera=im["location"], url=url(im), boxes=boxes(im), credit=im.get("credit", "")))
        counts[visit] += 1
    return rows


def whole_visits(images, n, rng, most=MAX_FRAMES):
    """All photos (at most `most`) of up to n visits, spread over cameras."""
    visits = defaultdict(list)
    for im in images:
        visits[im["seq_id"]].append(im)
    return [im for first in pick(images, n, rng)
            for im in sorted(visits[first["seq_id"]], key=lambda im: im["id"])[:most]]


def read_json(path):
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read([n for n in z.namelist() if n.endswith(".json")][0]))


def only_label(data):
    """label -> images that have only this label."""
    names = {c["id"]: c["name"].lower() for c in data["categories"]}
    kinds = defaultdict(set)
    for a in data["annotations"]:
        kinds[a["image_id"]].add(names[a["category_id"]])
    out = defaultdict(list)
    for im in data["images"]:
        if len(kinds.get(im["id"], ())) == 1:
            out[next(iter(kinds[im["id"]]))].append(im)
    return out


def caltech(root, rng):
    data = json.loads((root / "labels" / BOXES).read_text(encoding="utf-8"))
    splits = json.loads((root / "labels" / SPLITS).read_text(encoding="utf-8"))["splits"]
    cameras = assign_cameras(splits["train"], splits["val"], random.Random(29))  # as prepare_dataset.py
    labels = label_images(data)
    with open(root / "manifest.csv", encoding="utf-8", newline="") as f:
        used = {(r["split"], r["visit"]) for r in csv.DictReader(f) if r["label"] == "coyote"}
    pools = defaultdict(list)
    for im in data["images"]:
        if labels.get(im["id"], ("",))[0] == "coyote":
            split = cameras[str(im["location"])]
            # Training: visits the first dataset left out. Validation and test: the same visits, all photos.
            if ((split, im["seq_id"]) in used) == (split != "train"):
                pools[split].append(im)

    def boxes(im):
        return json.dumps([[round(v / s, 4) for v, s in zip(b, (im["width"], im["height"]) * 2)]
                           for b in labels[im["id"]][1]])

    def url(im):
        return IMAGE_URL + im["file_name"]

    rows = make_rows("train", "coyote-caltech", pick(pools["train"], CALTECH_EXTRA, rng), url, boxes)
    for split in ("val", "test"):
        rows += make_rows(split, "coyote-caltech", whole_visits(pools[split], 10 ** 6, rng), url, boxes)
    # Cows at night, from two test cameras. None are used for training.
    cows = [im for im in only_label(read_json(root / "labels" / IMAGE_LABELS))["cow"]
            if cameras.get(str(im["location"])) == "test" and not 6 <= int(im["date_captured"][11:13]) < 19]
    return rows + make_rows("test", "cattle-night", pick(cows, NIGHT_COWS, rng), url, lambda im: "")


def wsu(root, rng):
    """MegaDetector results are published for this dataset, so there is nothing to draw."""
    found = {}
    for im in read_json(root / "labels" / "wsu-lynx-boxes.zip")["images"]:
        found[im["file"]] = [(d["conf"], d["bbox"]) for d in im.get("detections") or [] if d["category"] == "1"]
    images = only_label(read_json(root / "labels" / "wsu-lynx.zip"))
    cameras = split_groups([im["location"] for v in images.values() for im in v], rng)
    rows = []
    for folder, (label, *wanted) in WSU.items():
        for split, n in zip(("train", "val", "test"), wanted):
            pool = [im for im in images[label] if cameras[im["location"]] == split]
            confs = {im["id"]: [c for c, _ in found.get(im["id"], [])] for im in pool}
            if split == "train":  # the labels are per visit, so make sure this photo shows the animal
                pool = [im for im in pool if max(confs[im["id"]], default=0) >= SURE
                        and not any(MAYBE < c < SURE for c in confs[im["id"]])]
                chosen = pick(pool, n, rng)
            else:  # keep every photo of the visit, if the animal shows up in at least one
                seen = {im["seq_id"] for im in pool if max(confs[im["id"]], default=0) >= MAYBE}
                chosen = whole_visits([im for im in pool if im["seq_id"] in seen], n, rng)
            rows += make_rows(split, folder, chosen,
                              lambda im: f"{BASE}/wsu-lynx/" + urllib.parse.quote(im["file_name"]),
                              lambda im: json.dumps([b for c, b in found.get(im["id"], []) if c >= SURE]))
    return rows


def night_cattle(root, old, first, last, wanted):
    """More Washington cattle photographed from hour `first` to hour `last`, from visits not in `old`."""
    rng, used, rows = random.Random(29), {r["visit"] for r in old}, []
    found = {im["file"]: [(d["conf"], d["bbox"]) for d in im.get("detections") or [] if d["category"] == "1"]
             for im in read_json(root / "labels" / "wsu-lynx-boxes.zip")["images"]}
    images = only_label(read_json(root / "labels" / "wsu-lynx.zip"))
    cameras = split_groups([im["location"] for v in images.values() for im in v], random.Random(29))  # as in wsu()
    best = lambda im: max((c for c, _ in found.get(im["id"], [])), default=0)
    at_night = [im for im in images["domestic cattle"] if not last <= int(im["datetime"][11:13]) < first
                and "wsu-" + hashlib.sha1(str(im["seq_id"]).encode()).hexdigest()[:12] not in used]
    for split, n in wanted.items():
        pool = [im for im in at_night if cameras[im["location"]] == split]
        if split == "train":
            pool = [im for im in pool if best(im) >= SURE
                    and not any(MAYBE < c < SURE for c, _ in found.get(im["id"], []))]
            chosen = pick(pool, n, rng)
        else:
            seen = {im["seq_id"] for im in pool if best(im) >= MAYBE}
            chosen = whole_visits([im for im in pool if im["seq_id"] in seen], n, rng)
        rows += make_rows(split, "cattle-wsu", chosen,
                          lambda im: f"{BASE}/wsu-lynx/" + urllib.parse.quote(im["file_name"]),
                          lambda im: json.dumps([b for c, b in found.get(im["id"], []) if c >= SURE]))
    return rows


def felidae(root, rng):
    images = only_label(read_json(root / "labels" / "felidae.zip"))
    cameras = split_groups([im["location"] for v in images.values() for im in v], rng)
    rows = []
    for folder, (label, *wanted) in FELIDAE.items():
        add_visits(images[label])
        for split, n in zip(("train", "val", "test"), wanted):
            pool = [im for im in images[label] if cameras[im["location"]] == split]
            chosen = pick(pool, n, rng) if split == "train" else whole_visits(pool, n, rng)
            rows += make_rows(split, folder, chosen,
                              lambda im: f"{BASE}/felidae-conservation-fund/" + urllib.parse.quote(im["file_name"]),
                              lambda im: UNKNOWN)
    return rows


def keep_in_one_split(rows):
    """Drop rows whose camera is also in a more important split: test first, then validation."""
    rank = {"train": 0, "val": 1, "test": 2}
    best = {}
    for r in rows:
        best[r["camera"]] = max(best.get(r["camera"], 0), rank[r["split"]])
    return [r for r in rows if rank[r["split"]] == best[r["camera"]]]


def inaturalist(root, rng):
    rows = []
    for folder, (taxon, *wanted) in INAT.items():
        images, last = [], 0
        while True:
            query = urllib.parse.urlencode({"taxon_name": taxon, "place_id": 1, "per_page": 200, "order_by": "id",
                                            "order": "asc", "id_above": last,
                                            "photo_license": "cc0,cc-by,cc-by-nc"})
            page = json.loads(fetch("https://api.inaturalist.org/v1/observations?" + query))["results"]
            if not page:
                break
            last = page[-1]["id"]
            for o in page:
                photo = next((p for p in o["photos"] if p.get("license_code") in ("cc0", "cc-by", "cc-by-nc")), None)
                if photo:
                    images.append(dict(id=photo["id"], location=f"user{o['user']['id']}", seq_id=o["id"],
                                       url=photo["url"].replace("/square.", "/large."),
                                       credit=f"{photo['attribution']} | inaturalist.org/observations/{o['id']}"))
            time.sleep(1)  # the site asks for about one request per second
        people = split_groups([im["location"] for im in images], rng)
        print(f"  {taxon}: {len(images)} photos by {len(people)} people")
        for split, n in zip(("train", "val", "test"), wanted):
            rows += make_rows(split, folder, pick([im for im in images if people[im["location"]] == split], n, rng),
                              lambda im: im["url"], lambda im: UNKNOWN)
    return keep_in_one_split(rows)  # some people photographed both sheep and goats


def save(rows, path=LIST):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["folder"], r["file"])))
    print(f"{len(rows)} photos in {path}")


def drop_blank_visits(rows, best):
    """Drop visits where no photo shows an animal. best: file -> highest MegaDetector confidence."""
    seen = {r["visit"] for r in rows if best.get(r["file"], 1) >= MAYBE}
    return [r for r in rows if r["visit"] in seen]


def draw_boxes(root, max_gb, model_path, path=LIST):
    """Download everything, then fill in the boxes marked UNKNOWN. Drops unclear training photos."""
    from ultralytics import YOLO

    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    random.Random(29).shuffle(rows)  # so that stopping early still leaves a balanced set
    rows = download(rows, root, max_gb)
    model, kept, best = YOLO(model_path), [], {}
    print(f"Drawing boxes on {sum(r['boxes'] == UNKNOWN for r in rows)} photos...", flush=True)
    for r in rows:
        if r["boxes"] == UNKNOWN:
            photo = root / "american" / folder_of(r) / r["file"]
            pred = model.predict(str(photo), imgsz=960, conf=MAYBE, verbose=False)[0]
            animals = [(c, b) for c, k, b in zip(pred.boxes.conf.tolist(), pred.boxes.cls.tolist(),
                                                 pred.boxes.xywhn.tolist()) if pred.names[int(k)] == "animal"]
            best[r["file"]] = max((c for c, _ in animals), default=0)
            if r["folder"].endswith("-inat"):
                if best[r["file"]] < SURE:
                    continue  # some iNaturalist photos show only a skull, wool or tracks
            elif r["split"] == "train" and (not animals or min(c for c, _ in animals) < SURE):
                continue
            r["boxes"] = json.dumps([[round(x - w / 2, 4), round(y - h / 2, 4), round(w, 4), round(h, 4)]
                                     for c, (x, y, w, h) in animals if c >= SURE])
        kept.append(r)
    save(drop_blank_visits(kept, best), path)


def main(argv=None):
    p = argparse.ArgumentParser(description="Choose the American photos.")
    p.add_argument("step", choices=["select", "boxes", "night"])
    p.add_argument("--root", required=True, help="same folder as prepare_dataset.py")
    p.add_argument("--max-gb", type=float, default=6.4, help="stop downloading after this much")
    args = p.parse_args(argv)
    root = Path(args.root)
    if args.step == "boxes":
        return draw_boxes(root, args.max_gb, root / "tools" / "md_v1000.0.0-sorrel.pt")
    if args.step == "night":
        with open(LIST, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for first, last, wanted in NIGHT_ROUNDS:
            rows += night_cattle(root, rows, first, last, wanted)
        return save(rows)
    rows = []
    for source in (caltech, wsu, felidae, inaturalist):
        new = source(root, random.Random(29))
        print(f"{source.__name__}: {len(new)} photos", flush=True)
        rows += new
    save(rows)


if __name__ == "__main__":
    sys.exit(main())
