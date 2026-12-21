"""Train our coyote model, starting from a small stock YOLO model.

The stock model already knows shapes, fur and legs from a large general photo
collection. We continue training it on our trail-camera photos ("fine-tuning"),
which needs far fewer images and hours than starting from nothing.

Run prepare_dataset.py first. Training needs an NVIDIA GPU: use the notebook
train_colab.ipynb on a free Google Colab GPU, or on your own GPU:

    python detection/train/train.py --data C:/Users/<you>/datasets/predator-camera/yolo/data.yaml

Add --quick to check the setup in a few minutes on any computer. The model from a
quick run is useless; it only proves that every step works.

The best model is saved as <out>/<name>/weights/best.pt. "Best" is judged on the
validation photos after every epoch (one pass over all training photos). The test
photos are never used here.
"""
import argparse
import sys
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fine-tune a small YOLO model on the coyote dataset.")
    p.add_argument("--data", help="data.yaml written by prepare_dataset.py")
    p.add_argument("--model", default="yolo11n.pt", help="starting weights (default: yolo11n.pt)")
    p.add_argument("--epochs", type=int, default=60, help="most passes over the training photos (default: 60)")
    p.add_argument("--patience", type=int, default=15,
                   help="stop early after this many epochs without improvement (default: 15)")
    p.add_argument("--imgsz", type=int, default=640, help="model input size (default: 640)")
    p.add_argument("--batch", type=int, default=16, help="photos per step; lower it if the GPU runs out of memory")
    p.add_argument("--out", help="folder for results (default: runs/ next to the dataset)")
    p.add_argument("--name", default="coyote", help="name of this training run (default: coyote)")
    p.add_argument("--resume", metavar="LAST_PT", help="continue an interrupted run from its weights/last.pt")
    p.add_argument("--quick", action="store_true", help="tiny run that only checks the setup")
    args = p.parse_args(argv)
    if not args.resume and not args.data:
        p.error("--data is required (or --resume)")
    return args


def main(argv=None):
    args = parse_args(argv)
    for needed in (args.resume, args.data):
        if needed and not Path(needed).is_file():
            sys.exit(f"File not found: {needed}")

    import torch
    from ultralytics import YOLO

    gpu = torch.cuda.is_available()
    if not gpu and not args.quick:
        sys.exit("No NVIDIA GPU found, and training on a CPU would take far too long.\n"
                 "Use detection/train/train_colab.ipynb, or add --quick to only check the setup.")

    if args.resume:
        model = YOLO(args.resume)
        model.train(resume=True)
    else:
        data = Path(args.data).resolve()
        out = Path(args.out).resolve() if args.out else data.parent.parent / "runs"
        settings = dict(epochs=args.epochs, patience=args.patience, imgsz=args.imgsz, batch=args.batch)
        name = args.name
        if args.quick:
            settings = dict(epochs=1, imgsz=320, batch=8, fraction=0.02)
            name += "-quick"
        # A run that stopped before its first epoch ended has nothing to resume: reuse its folder.
        # Any other existing run is kept, and this one gets a number added to its name.
        started = (out / name / "weights" / "last.pt").exists()
        model = YOLO(args.model)
        model.train(data=str(data), project=str(out), name=name, device=0 if gpu else "cpu",
                    workers=2, seed=0, exist_ok=not started, **settings)

    best = Path(model.trainer.best)
    print(f"\nBest model: {best} ({best.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
