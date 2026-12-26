"""Measure how well a model finds coyotes and avoids false alarms on test images.

Put test images in subfolders, one per kind of scene. The folder named after the
target ("coyote", or "coyote-" plus anything) holds images WITH a coyote; every
other folder holds images WITHOUT one:

    detection/datasets/test/
        coyote-color/     coyotes, split so infrared (night) accuracy shows up separately
        coyote-infrared/
        sheep/            the farm's own animals
        dog/              guard dogs and pets
        person/           people
        empty-infrared/   empty scenes, infrared

Then, with the detection venv active, from the repo root:

    python detection/evaluate.py detection/datasets/test --model yolo11n.pt

It prints the detection rate, false-alarm rate, precision and accuracy (the
design report's metrics), a per-folder breakdown, and how they change with the
confidence threshold. --csv saves one row per image, to look at what was missed.

To test every predator at once, use --target predators (the watch list in labels.py) or a
list such as --target "coyote,wolf". An animal then counts as found when it is flagged as ANY
of them, since that sets off an alert; a table also shows how often the name was right.
Write a name of two words with "_" in the folder name: mountain_lion/ or mountain_lion-idaho/.

Photos of the same visit can share a name before "__" (visit7__0.jpg, visit7__1.jpg).
Then the results are also given per visit: a coyote counts as found when at least one
photo of its visit is flagged, and one flagged photo is also enough for a false alarm.

Use images the model was NOT trained on, or the numbers will look too good.
These are single-image numbers; detect.py also needs several frames in a row,
which cuts false alarms further on video.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

from ultralytics import YOLO

from detect import IMAGE_EXTENSIONS, parse_renames
from labels import DEFAULT_WATCH, parse_labels
from metrics import ImageResult, by_animal, by_group, by_visit, is_target_group, pct, score

SWEEP = (0.25, 0.35, 0.5, 0.65, 0.8)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a model on a folder of test images.")
    p.add_argument("testset", help="folder with one subfolder per kind of scene")
    p.add_argument("--model", default="yolo11n.pt", help="model weights (default: yolo11n.pt)")
    p.add_argument("--target", default="coyote",
                   help="label to look for; its subfolder holds the positives (default: coyote). "
                        "Also takes a comma-separated list, or 'predators' for the whole watch list")
    p.add_argument("--conf", type=float, default=0.5, help="threshold for the main results (default: 0.5)")
    p.add_argument("--imgsz", type=int, default=640, help="model input size (default: 640)")
    p.add_argument("--rename", action="append", default=[], metavar="FROM=TO",
                   help="rename a model label for testing, e.g. sheep=coyote; can repeat")
    p.add_argument("--csv", help="save per-image results to this CSV file")
    return p.parse_args(argv)


def find_images(root: Path):
    """Yield (group, path) for every image under root's subfolders."""
    for path in sorted(root.rglob("*")):
        if not (path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS):
            continue
        rel = path.relative_to(root)
        if len(rel.parts) < 2:
            print(f"Skipping {rel}: put images in a subfolder such as coyote/ or sheep/.")
            continue
        yield rel.parts[0].lower(), path


def print_folders(results, conf):
    groups = by_group(results, conf)
    width = max(len(g) for g in groups)
    for g, (flagged, total, is_target) in groups.items():
        what = "found" if is_target else "flagged (false alarms)"
        print(f"  {g:<{width}}  {flagged:>4}/{total:<4} {pct(flagged / total):>7}  {what}")


def print_animals(results, conf):
    animals = by_animal(results, conf)
    width = max([len(a) for a in animals] + [6])
    print(f"  {'':<{width}}  caught as any predator   named correctly")
    for a, (caught, named, total) in animals.items():
        print(f"  {a:<{width}}  {caught:>5}/{total:<5} {pct(caught / total):>7}   {named:>5}/{total:<5} {pct(named / total):>7}")


def print_sweep(results, conf):
    print("  conf   detection  false alarms  precision")
    for t in sorted(set(SWEEP + (conf,))):
        st = score(results, t)
        print(f"  {t:.2f}   {pct(st.detection_rate):>9}  {pct(st.false_alarm_rate):>12}  {pct(st.precision):>9}")


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.testset)
    if not root.is_dir():
        sys.exit(f"Test set folder not found: {root}")
    wanted = set(DEFAULT_WATCH) if args.target.strip().lower() == "predators" else parse_labels(args.target)
    target = next(iter(wanted)) if len(wanted) == 1 else "predator"  # the word used in the output
    renames = parse_renames(args.rename)

    images = list(find_images(root))
    if not images:
        sys.exit(f"No images found in subfolders of {root}")

    model = YOLO(args.model)
    lowest = min(SWEEP + (args.conf,))
    results = []
    infer_s = 0.0
    for i, (group, path) in enumerate(images, 1):
        t0 = time.perf_counter()
        # Run once at the lowest threshold; stricter thresholds are applied afterwards.
        pred = model.predict(str(path), imgsz=args.imgsz, conf=lowest, verbose=False)[0]
        infer_s += time.perf_counter() - t0
        best, best_name = 0.0, ""
        for cls, conf in zip(pred.boxes.cls.tolist(), pred.boxes.conf.tolist()):
            name = pred.names[int(cls)].lower()
            name = renames.get(name, name)
            if name in wanted and conf > best:
                best, best_name = conf, name
        results.append(ImageResult(str(path), group, is_target_group(group, wanted), best, best_name))
        if i % 50 == 0:
            print(f"  {i}/{len(images)} images...", flush=True)

    s = score(results, args.conf)
    print()
    print(f"Model {args.model} at {args.imgsz}px, looking for '{target}'.")
    if renames:
        print("Renaming labels: " + ", ".join(f"{k} -> {v}" for k, v in renames.items()))
    print(f"{len(results)} images: {s.positives} with a {target}, {s.negatives} without, "
          f"in {len({r.group for r in results})} folder(s).")
    if not s.positives:
        print(f"Warning: no '{target}/' folder, so the detection rate can't be measured.")

    print(f"\nAt confidence {args.conf:.2f}:")
    print(f"  Detection rate   {s.tp:>4}/{s.positives:<4} {pct(s.detection_rate):>7}   {target}s found")
    print(f"  False-alarm rate {s.fp:>4}/{s.negatives:<4} {pct(s.false_alarm_rate):>7}   "
          f"images without a {target} that were flagged")
    print(f"  Precision        {s.tp:>4}/{s.tp + s.fp:<4} {pct(s.precision):>7}   alerts that were real")
    print(f"  Accuracy         {s.tp + s.tn:>4}/{len(results):<4} {pct(s.accuracy):>7}   images judged correctly")

    if len(wanted) > 1:
        print("\nBy animal:")
        print_animals(results, args.conf)

    print("\nBy folder:")
    print_folders(results, args.conf)

    print("\nThreshold sweep (higher = fewer false alarms, more missed coyotes):")
    print_sweep(results, args.conf)

    visits = by_visit(results)
    if len(visits) < len(results):
        v = score(visits, args.conf)
        print(f"\nPER VISIT, at least one photo flagged at confidence {args.conf:.2f}:")
        print(f"  Detection rate   {v.tp:>4}/{v.positives:<4} {pct(v.detection_rate):>7}   {target} visits found")
        print(f"  False-alarm rate {v.fp:>4}/{v.negatives:<4} {pct(v.false_alarm_rate):>7}   "
              f"visits without a {target} that were flagged")
        if len(wanted) > 1:
            print_animals(visits, args.conf)
        print_folders(visits, args.conf)
        print("Threshold sweep per visit:")
        print_sweep(visits, args.conf)

    print(f"\nModel time: {infer_s / len(results) * 1000:.0f} ms per image on average.")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "folder", f"has_{target}", f"best_{target}_confidence",
                        f"flagged_at_{args.conf:.2f}", "correct", "called"])
            for r in results:
                flagged = r.score >= args.conf
                w.writerow([r.path, r.group, r.has_target, f"{r.score:.3f}", flagged, flagged == r.has_target, r.label])
        print(f"Per-image results saved to {args.csv}")


if __name__ == "__main__":
    main()
