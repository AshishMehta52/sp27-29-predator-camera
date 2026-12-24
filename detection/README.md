# Detection

Python code that watches a camera, confirms animals over several frames, sets off
the deterrent for predators, and sends events to the backend
(format: [`docs/event-format.md`](../docs/event-format.md)).
It runs on a laptop now and will run on the Raspberry Pi later.

| File | What it does |
|---|---|
| `detect.py` | Main script: reads frames, runs the model, confirms, triggers the deterrent, sends events |
| `confirm.py` | Multi-frame confirmation and cooldown (no third-party libraries) |
| `labels.py` | Which animals may become events: wild predators only, never livestock, pets or people |
| `events.py` | Builds event JSON and sends it, queueing events while the backend is unreachable |
| `evaluate.py` | Measures detection rate and false-alarm rate on a folder of test images |
| `metrics.py` | The math behind those numbers (no third-party libraries) |
| `train/prepare_dataset.py` | Downloads and prepares the coyote training, validation and test images |
| `train/prepare_livestock.py` | Downloads cattle, goat and sheep photos to test for false alarms |
| `train/train.py` | Trains the coyote model from the stock one |
| `train/train_colab.ipynb` | Notebook that downloads the photos, trains and measures the model on a free Google Colab GPU |
| `send_test_event.py` | Sends one fake event, for testing the backend without a model |
| `tests/` | Unit tests for `confirm.py`, `events.py`, `labels.py`, `metrics.py`, `prepare_dataset.py` and `prepare_livestock.py` |

## Setup (once)

From the repo root, in PowerShell:

```
python -m venv detection\.venv
detection\.venv\Scripts\activate
pip install -r detection\requirements.txt
```

This installs Ultralytics, PyTorch and OpenCV (about 1 GB) into `detection\.venv`,
which git ignores. On macOS/Linux, activate with `source detection/.venv/bin/activate`.

Note: Ultralytics is licensed AGPL-3.0. That's fine for a class project, but check it
before using this code anywhere else.

## Run it

Start the backend first (see the main README), then with the venv active:

```
python detection\detect.py --source 0 --show          # laptop webcam, window with boxes (q quits)
python detection\detect.py --source clip.mp4          # a video file
python detection\detect.py --source photo.jpg --rename sheep=coyote
```

The first run downloads the stock `yolo11n.pt` model (about 5 MB) into the current folder.
Useful options (`--help` lists all):

| Option | Default | Meaning |
|---|---|---|
| `--conf` | 0.5 | Confidence a detection needs in each frame |
| `--frames` | 5 | Frames in a row needed to confirm |
| `--cooldown` | 60 | Seconds before the same animal can alert again |
| `--watch` | coyote, fox, bobcat, wolf, bear, raccoon | Labels that may become events |
| `--predators` | coyote | Labels that set off the deterrent |
| `--imgsz` | 640 | Model input size; try 320 on the Pi for speed |
| `--rename` | none | Test-only label swap, e.g. `sheep=coyote` (see below) |
| `--no-send` | off | Don't contact the backend; just print |

Every 10 seconds, and at the end, it prints frames per second and model time per frame,
which is what we need for benchmarking on the Pi.

## How a detection becomes an alert

1. The model finds animals in a frame. Only labels on the watch list count, and by
   default that's wild predators. Livestock, dogs, cats and people are **never**
   reported, even if added to `--watch`. The design report requires ignoring them, and
   a farm camera sees them all day, so reporting them would bury the real alerts.
   Other wild predators show up on the dashboard (in green) but don't set off the
   deterrent; only `--predators` (coyote) does.
2. `confirm.py` counts frames in a row with the same animal above `--conf`. It allows
   one missed frame, because models often blink. At `--frames` it confirms, keeping the
   most confident frame as the snapshot, then ignores that animal for `--cooldown` seconds.
3. For a predator, the deterrent goes off **first**, so it works with no internet. It is
   simulated on a laptop and will drive the speaker and strobe through GPIO on the Pi.
4. `events.py` sends the event with a 640 px JPEG snapshot. If the backend is down, the
   event waits in a queue and is retried every 30 seconds.

## What we learned from the stock model (Dec 2026)

The stock `yolo11n.pt` model is trained on COCO, which has no coyote class. We tested
it on two public-domain photos:

- A trail-camera shot with a coyote half-hidden behind rocks: **not detected at all**,
  even zoomed in.
- A clear, close-up coyote: detected as **"sheep" (52%)**. Since sheep are never
  reported, the stock model would silently miss this coyote too.

So we must fine-tune a model on labelled coyote images, ideally night-time IR and
trail-camera shots like our camera will take. Until then, `--rename sheep=coyote` lets
us test the rest of the pipeline. It is not for real use.

On a laptop CPU the stock model took about 60 to 75 ms per frame at 640 px.

## Coyote dataset (`train/prepare_dataset.py`)

```
python detection\train\prepare_dataset.py --root C:\Users\<you>\datasets\predator-camera
```

This downloads about 6,000 photos (roughly 2.5 GB, 1.3 GB once shrunk) from
[Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps): real trail-camera
photos with boxes already drawn. Keep `--root` **outside OneDrive and this repo**. The same
command gives everyone on the team the same dataset.

| | Training | Validation | Test |
|---|---|---|---|
| Coyote | 1,500 | 200 | 400 |
| Dog, fox, bobcat, raccoon, cat, deer, rabbit | 2,383 | 213 | 800 |
| Empty (no animal; some show people) | 400 | 60 | 100 |

- **Split by camera:** no camera is in two splits, so the model can't score well by
  memorising a background.
- **One photo per visit:** cameras take bursts, and near-identical frames add little.
- **Color and infrared are kept apart** in the test set (`coyote-color/`, `coyote-infrared/`),
  because the report names night accuracy as a risk. "Color" includes some night photos
  taken with a white flash.
- **Empty scenes** come only from visits people labelled empty. At first we used photos
  without a box, but some of them showed coyotes.

Known gaps: the training photos have **no livestock** (see the livestock test under Results).
The validation set has no cats. A few labels are wrong, such as a person boxed as a dog.

Use `yolo/data.yaml` for training, `valset/` to choose the confidence threshold and `testset/`
for the final `evaluate.py` numbers. Never train or tune on the test images.

License: [CDLA-Permissive 1.0](https://cdla.io/permissive-1-0/). Cite in the final report: S. Beery,
G. Van Horn, P. Perona, "Recognition in Terra Incognita," ECCV 2018.

## Train the model (`train/train_colab.ipynb`)

Training needs an NVIDIA GPU, so we use a free one from Google Colab:

1. Open the notebook:
   [train_colab.ipynb in Colab](https://colab.research.google.com/github/AshishMehta52/sp27-29-predator-camera/blob/main/detection/train/train_colab.ipynb)
   (it must be pushed to GitHub first).
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Run the cells from top to bottom. The last one downloads `coyote.pt`.
4. Save it as `detection\models\coyote.pt`. Git ignores model files, so share it another way.
5. Try it, now without `--rename`:

```
python detection\detect.py --source photo.jpg --model detection\models\coyote.pt
```

How it works: `train.py` starts from the stock model, which already knows general shapes, and
continues training it on our photos (fine-tuning). After each pass over the photos (an epoch)
it checks the validation photos, keeps the best version, and stops after 15 epochs without
improvement. An interrupted run continues with `--resume <run>/weights/last.pt`.

To check the setup on a laptop without a GPU (a minute or two; the resulting model is useless):

```
python detection\train\train.py --quick --data C:\Users\<you>\datasets\predator-camera\yolo\data.yaml
```

## Results

First trained model, December 2026: `yolo11n` at 640 px, stopped by itself after 57 epochs.
Measured on the 1,300 test photos at confidence 0.5. The stock model has no coyote label, so
every "dog" counts as a coyote for it (`--rename dog=coyote`).

| Measure | Stock model | Our model |
|---|---|---|
| Coyotes found | 15.8% (63 of 400) | **63.5%** (254 of 400) |
| ...in color / infrared | 25.5% / 10.4% | 59.6% / 65.6% |
| False alarms | 12.6% (113 of 900) | **2.7%** (24 of 900) |
| ...on dogs, color / infrared | 41.0% / 25.9% | 0.6% / 7.4% |
| Alerts that were real | 35.8% | **91.4%** |

**Livestock test.** Farm animals weren't in training, so we checked them separately, on
536 photos from WCS Camera Traps:

| Animal | Called a coyote |
|---|---|
| Sheep | **14.8%** (25 of 169) |
| Goats | 6.2% (11 of 178) |
| Cattle | 5.8% (11 of 189) |

Raising the confidence to 0.8 cuts this to 2.8% overall, but then only 47.5% of the test
coyotes are found, so the fix is to train on livestock too. Limits: almost all these photos
were taken by day, nearly all in Kenya, so night-time livestock is still untested. To repeat it:

```
python detection\train\prepare_livestock.py --root C:\Users\<you>\datasets\predator-camera
python detection\evaluate.py C:\Users\<you>\datasets\predator-camera\livestock --model detection\models\coyote.pt
```

Livestock photos: Wildlife Conservation Society, [WCS Camera Traps](https://lila.science/datasets/wcscameratraps),
CDLA-Permissive 1.0.

## Measuring accuracy (`evaluate.py`)

The design report grades the model on detection accuracy and false-alarm rate.
`evaluate.py` measures both on a folder of test images, one subfolder per kind of
scene. Folders named `coyote` or `coyote-...` hold images **with** a coyote; every other
folder holds images **without** one:

```
detection/datasets/test/      (git ignores detection/datasets/)
    coyote/         coyotes, day and night
    sheep/          the farm's own animals
    dog/            guard dogs and pets
    person/         people
    empty-night/    empty scenes, infrared
```

```
python detection\evaluate.py detection\datasets\test --model yolo11n.pt --csv results.csv
```

It prints:

- **Detection rate:** coyote images the model flagged. Missed coyotes are the costly error.
- **False-alarm rate:** images without a coyote that were flagged anyway.
- **Precision:** the share of alerts that were real.
- **Accuracy:** images judged correctly. Don't lead with this one: on our 6-image
  sample, the stock model scored 66.7% accuracy while finding **0%** of the coyotes,
  because most images had no coyote.
- A **per-folder** breakdown, such as how many sheep images caused a false alarm.
- A **threshold sweep**: how the numbers change with `--conf`, to choose the setting.

`--csv` saves one row per image, so you can open the misses and false alarms.

Tips for a fair test set:

- Use images the model was **not** trained on, or the numbers will look too good.
- Include night infrared shots in every folder, since night accuracy is a named risk
  in the report, and include what this farm's camera will really see.
- Aim for at least 100 images per folder; with a handful, one image changes the
  result by many percent.
- These are single-image numbers. `detect.py` also needs 5 frames in a row, which
  cuts false alarms further on video.

## Known limitations

- Sending blocks the frame loop while the backend is unreachable (a few seconds per
  retry). Moving sending to a background thread would fix this.
- Queued events live in memory and are lost if the script stops.
- `--source` uses OpenCV. On the Pi, the camera module may need Picamera2 instead.

## Tests

```
python -m unittest discover -s detection/tests
```

These need only plain Python, not the venv.

## Next steps

1. Add cattle, goats and sheep to the training photos (from other cameras than the livestock
   test) and train again, then find livestock photos taken at night.
2. Benchmark on the Pi 5: export the model to NCNN or ONNX and try `--imgsz 320`.
3. Replace `trigger_deterrent()` with real GPIO control.
