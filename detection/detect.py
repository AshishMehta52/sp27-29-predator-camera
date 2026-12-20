"""Watch a camera or video, confirm animals over several frames, and report them.

Pipeline for each frame:
  1. Read a frame (webcam, video file, or a single image repeated).
  2. Run the object-detection model on it.
  3. Keep only animals on the watch list (labels.py: wild predators; livestock,
     dogs and people are never reported), and feed them to the Confirmer
     (confirm.py), which says "confirmed" only after several frames in a row.
  4. On a confirmed predator: trigger the deterrent first (it must work offline),
     then send the event to the backend (events.py queues it if offline).

Examples (from the repo root, with the detection venv active):
  python detection/detect.py --source 0 --show                # laptop webcam
  python detection/detect.py --source clip.mp4                # a video file
  python detection/detect.py --source coyote.jpg --rename sheep=coyote

A stock model trained on the COCO dataset has no "coyote" class. In our tests it
missed a half-hidden coyote entirely and called a clear one a "sheep", so we must
train our own model. Until then, --rename lets us test the rest of the pipeline.
"""
import argparse
import sys
import time

import cv2
from ultralytics import YOLO

from confirm import Confirmer
from events import EventSender, build_event
from labels import DEFAULT_WATCH, parse_labels, watch_list

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Predator-detection prototype.")
    p.add_argument("--source", default="0",
                   help="webcam index (0), video file, or image file (default: 0)")
    p.add_argument("--model", default="yolo11n.pt",
                   help="model weights; stock names download on first use (default: yolo11n.pt)")
    p.add_argument("--imgsz", type=int, default=640,
                   help="model input size; smaller is faster, e.g. 320 on the Pi (default: 640)")
    p.add_argument("--conf", type=float, default=0.5, help="per-frame confidence threshold (default: 0.5)")
    p.add_argument("--frames", type=int, default=5, help="frames in a row needed to confirm (default: 5)")
    p.add_argument("--cooldown", type=float, default=60, help="seconds before re-alerting the same animal (default: 60)")
    p.add_argument("--watch", default=",".join(DEFAULT_WATCH),
                   help="comma-separated labels to report; livestock, pets and people are always "
                        "refused (default: %(default)s)")
    p.add_argument("--predators", default="coyote", help="labels that set off the deterrent (default: coyote)")
    p.add_argument("--rename", action="append", default=[], metavar="FROM=TO",
                   help="rename a model label for testing, e.g. sheep=coyote; can repeat")
    p.add_argument("--device-id", default="camera-01", help="camera name sent to the backend")
    p.add_argument("--backend", default="http://localhost:8080", help="backend URL")
    p.add_argument("--no-send", action="store_true", help="don't contact the backend; just print")
    p.add_argument("--show", action="store_true", help="show a window with boxes (press q to quit)")
    p.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = no limit)")
    p.add_argument("--image-frames", type=int, default=10,
                   help="when --source is an image, how many times to feed it (default: 10)")
    return p.parse_args(argv)


def parse_renames(pairs):
    renames = {}
    for pair in pairs:
        old, sep, new = pair.partition("=")
        if not sep or not old.strip() or not new.strip():
            sys.exit(f"--rename expects FROM=TO, got {pair!r}")
        renames[old.strip().lower()] = new.strip().lower()
    return renames


def open_frames(source, image_frames):
    """Yield BGR frames from a webcam index, video file, or image file."""
    if source.lower().endswith(IMAGE_EXTENSIONS):
        image = cv2.imread(source)
        if image is None:
            sys.exit(f"Could not read image {source}")
        for _ in range(image_frames):
            yield image
        return

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def jpeg_snapshot(frame, max_width=640, quality=70):
    """Shrink and JPEG-encode a frame so the event stays small."""
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


def trigger_deterrent(label):
    """Placeholder: on the Pi this will switch on the speaker and strobe through GPIO."""
    print(f"*** DETERRENT ON for {label} (simulated on this computer) ***")


def main(argv=None):
    args = parse_args(argv)
    renames = parse_renames(args.rename)
    watch, refused = watch_list(parse_labels(args.watch))
    predators = parse_labels(args.predators)
    if refused:
        print(f"Not watching {', '.join(sorted(refused))}: livestock, pets and people are never reported.")
    if predators - watch:
        print(f"Warning: {', '.join(sorted(predators - watch))} can't set off the deterrent "
              f"because it isn't on the watch list.")

    model = YOLO(args.model)
    confirmer = Confirmer(frames_needed=args.frames, min_confidence=args.conf, cooldown_s=args.cooldown)
    sender = None if args.no_send else EventSender(args.backend)

    print(f"Model {args.model} at {args.imgsz}px, confirming after {args.frames} frames "
          f"at {args.conf:.0%}+. Watching: {', '.join(sorted(watch))}. "
          f"Predators: {', '.join(sorted(predators))}.")
    if renames:
        print("Renaming labels: " + ", ".join(f"{k} -> {v}" for k, v in renames.items()))

    frames = 0
    infer_ms_total = 0.0
    started = time.monotonic()
    last_report = started

    for frame in open_frames(args.source, args.image_frames):
        frames += 1
        t0 = time.perf_counter()
        result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        infer_ms_total += (time.perf_counter() - t0) * 1000
        # Apply --rename to the class names too, so the boxes drawn on the snapshot match.
        result.names = {i: renames.get(n.lower(), n.lower()) for i, n in result.names.items()}

        detections = []
        for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            label = result.names[int(cls)]
            if label in watch:
                detections.append((label, conf))

        # Draw boxes only when there is something to show; the snapshot includes them.
        shown = result.plot() if (detections or args.show) else frame
        now = time.monotonic()

        for confirmed in confirmer.update(detections, shown, now):
            is_predator = confirmed.label in predators
            print(f"CONFIRMED {confirmed.label} ({confirmed.confidence:.0%}) on frame {frames}")
            if is_predator:
                trigger_deterrent(confirmed.label)
            if sender:
                sender.send(build_event(args.device_id, confirmed.label, confirmed.confidence,
                                        is_predator, jpeg_snapshot(confirmed.frame)))

        if sender:
            sender.flush()  # retries anything queued while the backend was down

        if now - last_report >= 10:
            print(f"{frames} frames, {frames / (now - started):.1f} fps overall, "
                  f"model {infer_ms_total / frames:.0f} ms/frame")
            last_report = now

        if args.show:
            cv2.imshow("Predator camera (q to quit)", shown)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if args.max_frames and frames >= args.max_frames:
            break

    elapsed = time.monotonic() - started
    if frames:
        print(f"Done: {frames} frames in {elapsed:.1f} s ({frames / elapsed:.1f} fps), "
              f"model {infer_ms_total / frames:.0f} ms/frame on average.")
    if sender and sender.pending:
        print(f"Warning: {sender.pending} event(s) could not be sent to {sender.url}.")
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
