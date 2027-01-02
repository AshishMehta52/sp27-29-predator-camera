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
| `measure_latency.py` | Measures the time from an animal appearing to the alert |
| `train/prepare_dataset.py` | Downloads and prepares the coyote training, validation and test images |
| `train/prepare_american.py` | Adds American photos of predators and livestock, for training and testing |
| `train/american_photos.csv` | The list of coyote and livestock photos: address, split, boxes, and credit where needed |
| `train/predator_photos.csv` | The same for ten more animals that attack livestock |
| `train/build_american_list.py`, `build_predator_list.py` | How those lists were made (not needed for training) |
| `train/prepare_livestock.py` | Downloads livestock photos from Kenya, for an extra false-alarm test only |
| `train/train.py` | Trains our model from the stock one |
| `train/train_colab.ipynb` | Notebook that downloads the photos, trains and measures the model on a free Google Colab GPU |
| `send_test_event.py` | Sends one fake event, for testing the backend without a model |
| `tests/` | Unit tests for `confirm.py`, `events.py`, `labels.py`, `metrics.py`, `measure_latency.py` and the dataset scripts |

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
| `--watch` | coyote, wolf, mountain lion, bear, fox, bobcat, raccoon, hog, opossum, skunk | Labels that may become events |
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

Known gaps: this set has **no livestock** and only 30 coyote cameras for training, so we add American photos below.
The validation set has no cats. A few labels are wrong, such as a person boxed as a dog.

Use `yolo/data-american.yaml` for training (see below; `yolo/data.yaml` is this set alone), `valset/` to choose the confidence threshold and `testset/`
for the final `evaluate.py` numbers. Never train or tune on the test images.

License: [CDLA-Permissive 1.0](https://cdla.io/permissive-1-0/). Cite in the final report: S. Beery,
G. Van Horn, P. Perona, "Recognition in Terra Incognita," ECCV 2018.

## American photos (`train/prepare_american.py`)

```
python detection\train\prepare_american.py --root C:\Users\<you>\datasets\predator-camera
```

Add `--skip-test` to leave out the 4,284 test photos until the final test. The Colab notebook does
this, so that more of the free GPU time goes to training.

Our first model learned coyotes from only 30 cameras and had never seen a farm animal. This adds
about 15,600 photos (about 17 GB to download, 2.5 GB once shrunk), all taken in the USA. First,
8,737 photos of coyotes, foxes and livestock (`american_photos.csv`):

| Photos (visits) | Training | Validation | Test |
|---|---|---|---|
| Coyotes, Washington | 750 | 117 (30) | 354 (90) |
| Coyotes, California | 667 | 54 (25) | 151 (60) |
| Coyotes, Southwest (more of the first set) | 200 | 461 (200) | 904 (400) |
| Foxes, California | 168 | 33 (15) | 93 (40) |
| Cattle, Washington | 1,300 | 384 (98) | 197 (50) |
| Cattle, California | 67 | - | 38 (15) |
| Cattle at night, Southwest | - | - | 200 |
| Cattle, Florida, California and Colorado (NACTI) | 773 | 141 (72) | 247 (129) |
| Cattle, Idaho | 126 | - | 96 (48) |
| Sheep, across the USA | 452 | 42 | 87 |
| Goats, across the USA | 503 | 43 | 89 |

- **More places:** training now has coyotes from 479 cameras instead of 30.
- **Visits:** a visit is one animal passing the camera, often several photos. Validation and test
  keep all photos of a visit (at most 4), so `evaluate.py` can also report results per visit.
- **Boxes:** for Washington, California, sheep and goats, [MegaDetector](https://github.com/agentmorris/MegaDetector)
  (an animal finder) drew the boxes; the species is the dataset's own label. We checked a sample by eye.
- **Cattle, sheep and goats are animals of their own**, so the model learns to tell a cow from a bear.
  They are never reported. (For the second and third models livestock had no boxes, which only
  says "nothing here". The third model then called some cows bears and hogs, see Results.)
- **More cattle at night:** the third model called cows hogs at night, so we added 1,276 Washington
  photos. The first 734 were taken from 7 pm to 6 am, but summer evenings are still light there and
  only 245 are infrared. The other 542 are from 9 pm to 4 am, and 423 are infrared. In total 568 of
  1,367 training and 129 of 384 validation cattle photos are infrared.
- **Cattle from the hogs' cameras:** the fourth model learned which animals come from which photo source.
  We showed it a sample of the new cattle before training on them: it called 203 of 258 NACTI night
  cows hogs, and Idaho cows bears, wolves or mountain lions, the only Idaho animals it knew. So cattle
  now come from both. Many are from 9 pm to 4 am, but most NACTI cameras use a white flash: only 68 of
  the 773 NACTI and 83 of the 126 Idaho training photos are infrared.
- **Still missing:** cattle from the Southwest in training. The only cameras with them are in
  validation and test.
- **Split by camera**, and by photographer for iNaturalist, so nothing is shared between splits.

Limits: sheep and goats were photographed by people, mostly by day and close up, not by trail
cameras. **Sheep and goats at night are still untested.** A few labels are wrong.

Sources: Caltech Camera Traps; [WSU Lynx](https://lila.science/datasets/wsu-lynx) (Washington) and
[Felidae Conservation Fund](https://lila.science/datasets/felidae-conservation-fund) (California), all
CDLA-Permissive 1.0; NACTI and Idaho cattle as in the next section (the Idaho photos may not be sold);
[iNaturalist](https://www.inaturalist.org) (sheep and goats). Each iNaturalist
photographer is credited in `american_photos.csv`. Many of those photos allow **non-commercial use
only**, so leave them out if this ever becomes a product.

### Ten more animals (`predator_photos.csv`)

Coyotes cause the most sheep losses in the USA, then dogs, then mountain lions, but they aren't the
only danger. This list adds 6,878 photos, and training gets 851 new cameras. The rules are the same:

| Photos (visits) | Training | Validation | Test |
|---|---|---|---|
| Wolf | 490 | 132 (44) | 349 (118) |
| Mountain lion | 611 | 113 (40) | 284 (100) |
| Bear | 528 | 105 (39) | 238 (84) |
| Bobcat | 492 | 78 (29) | 207 (80) |
| Fox | 470 | 29 (15) | 83 (40) |
| Raccoon | 311 | 74 (30) | 180 (79) |
| Hog | 369 | 54 (20) | 200 (78) |
| Opossum | 314 | 34 (15) | 108 (50) |
| Skunk | 378 | 37 (15) | 94 (48) |
| Dog | 400 | 31 (15) | 85 (40) |

- **Dogs** are in training so the model can tell them from wolves and coyotes. They are still never
  reported: a camera can't tell a stray from the farm's own guard dog.
- **Not included:** grizzly bears and eagles. None of the photo sets we use has labels for them.
- **Limits:** opossums and skunks are tested only in California, and wolves only in Idaho and
  Washington. All bears are black bears.

Sources: WSU Lynx and Felidae as above; [NACTI](https://lila.science/datasets/nacti) (USDA),
[ENA24](https://lila.science/datasets/ena24detection) and
[Oregon Critters](https://lila.science/datasets/oregon-critters), all CDLA-Permissive 1.0;
[AMMonitor](https://lila.science/datasets/ammonitor-camera-traps) (Northeast), public domain;
[Idaho Camera Traps](https://lila.science/datasets/idaho-camera-traps), from the Idaho Department of
Fish and Game: fine for publications with credit, but **the photos may not be sold**.

## Train the model (`train/train_colab.ipynb`)

Training needs an NVIDIA GPU, so we use a free one from Google Colab:

1. Open the notebook:
   [train_colab.ipynb in Colab](https://colab.research.google.com/github/AshishMehta52/sp27-29-predator-camera/blob/main/detection/train/train_colab.ipynb)
   (it must be pushed to GitHub first).
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Run the cells from top to bottom. The last one downloads `predators-results.zip`.
   To save GPU time, first upload our last model, `predators-livestock.pt`, as step 3 of the notebook says.
4. Save the `predators-cattle.pt` in it in `detection\models\`, next to the coyote models. Git ignores model files, so share it another way.
5. Try it, now without `--rename`:

```
python detection\detect.py --source photo.jpg --model detection\models\predators-cattle.pt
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
coyotes are found, so the next model also trains on livestock. Limits: almost all these photos
were taken by day, nearly all in Kenya, and we never train on them. To repeat it:

```
python detection\train\prepare_livestock.py --root C:\Users\<you>\datasets\predator-camera
python detection\evaluate.py C:\Users\<you>\datasets\predator-camera\livestock --model detection\models\coyote.pt
```

Livestock photos: Wildlife Conservation Society, [WCS Camera Traps](https://lila.science/datasets/wcscameratraps),
CDLA-Permissive 1.0.

**Our goal: at least 90% of coyote visits found, with at most 5% false alarms.** The camera takes
several photos as a coyote passes, so one good photo is enough. One bad photo also makes a whole
visit a false alarm. The second model (`coyote-american`: `yolo11s`, trained with the American coyote
and livestock photos, 70 epochs) almost gets there:

| Per visit, confidence 0.5 | First model | Second model |
|---|---|---|
| **Coyote visits found** | 78.0% (429 of 550) | **89.8%** (494 of 550) |
| ...Washington / California / Southwest | 87.8% / 80.0% / 75.5% | 98.9% / 100% / 86.2% |
| **False alarms** | 8.7% (42 of 481) | **6.7%** (32 of 481) |
| ...foxes | 35.0% (14 of 40) | 40.0% (16 of 40) |
| ...cattle at night | 10.5% (21 of 200) | 6.0% (12 of 200) |
| ...cattle, other cameras | 3.1% (2 of 65) | 1.5% (1 of 65) |
| ...goats / sheep | 3.4% / 2.3% | 0% / 3.4% |

At confidence 0.65 the second model's false alarms drop to 4.8%, and it finds 87.1% of the visits.
Per single photo it finds 78.0%. On the 1,300 older test photos it finds 74.5% of the coyotes, but
false alarms rose from 2.7% to 7.8%, mostly foxes, raccoons and bobcats.

```
python detection\evaluate.py C:\Users\<you>\datasets\predator-camera\american\test --model detection\models\coyote-american.pt
```

**The next goal: at least 90% of the visits of every predator caught**, again with at most 5% false
alarms. "Caught" means flagged as any predator, because even a wolf called a coyote sets off an
alert. This is where the second model stands. It knows only coyotes, foxes, bobcats and raccoons:

| Per visit, confidence 0.5 | Caught | Named correctly |
|---|---|---|
| Coyote | 91.8% (505 of 550) | 88.2% |
| Wolf | 90.7% (107 of 118) | 0% |
| Raccoon | 87.3% (69 of 79) | 21.5% |
| Fox | 85.0% (68 of 80) | 47.5% |
| Bobcat | 81.2% (65 of 80) | 20.0% |
| Mountain lion | 77.0% (77 of 100) | 0% |
| Opossum | 58.0% (29 of 50) | 0% |
| Hog | 51.3% (40 of 78) | 0% |
| Skunk | 47.9% (23 of 48) | 0% |
| Bear | 28.6% (24 of 84) | 0% |
| **All predators** | **79.5%** (1,007 of 1,267) | |
| **False alarms** | **7.7%** (37 of 481) | |
| ...livestock / dogs | 5.4% / 32.5% | |

```
python detection\evaluate.py C:\Users\<you>\datasets\predator-camera\american\test --target predators --model detection\models\coyote-american.pt
```

**The third model** (`predators`: `yolo11s`, 14 animals, 60 epochs, best at epoch 49) learned all ten
predators. It reaches the first half of the goal but **not the second: it mistakes too many cows for
predators.** We chose confidence 0.55 on the validation photos before looking at the test photos:

| Per visit, test photos | Second model, 0.5 | Third model, 0.55 | Named correctly |
|---|---|---|---|
| Wolf | 90.7% | **96.6%** (114 of 118) | 79.7% |
| Fox | 85.0% | **96.2%** (77 of 80) | 82.5% |
| Mountain lion | 77.0% | **96.0%** (96 of 100) | 85.0% |
| Bear | 28.6% | **94.0%** (79 of 84) | 94.0% |
| Coyote | 91.8% | **92.7%** (510 of 550) | 87.1% |
| Raccoon | 87.3% | **88.6%** (70 of 79) | 78.5% |
| Bobcat | 81.2% | **86.2%** (69 of 80) | 67.5% |
| Skunk | 47.9% | **81.2%** (39 of 48) | 79.2% |
| Hog | 51.3% | **78.2%** (61 of 78) | 67.9% |
| Opossum | 58.0% | **78.0%** (39 of 50) | 72.0% |
| **All predators** | 79.5% | **91.1%** (1,154 of 1,267) | |
| **False alarms** | **7.7%** (37 of 481) | 16.6% (80 of 481) | |
| ...cattle at night | 9.5% (19 of 200) | 27.0% (54 of 200) | |
| ...cattle, other cameras | 3.1% (2 of 65) | 18.5% (12 of 65) | |
| ...goats / sheep | 0% / 3.4% | 1.1% / 1.1% | |
| ...dogs | 32.5% (13 of 40) | 30.0% (12 of 40) | |

- **What goes wrong:** at night it calls cows hogs, by day it calls black cows bears. Training had
  livestock only as "nothing here", and only 68 of its 417 cattle photos were infrared.
- **Why validation missed it:** it showed 4.3% false alarms, but only 5 of its cattle photos were infrared.
- **A higher confidence doesn't fix it.** At 0.85 false alarms are 7.1%, but it catches only 75.7%. The
  second model catches 78.1% with the same false alarms.
- **So we kept using `coyote-american.pt`.** The next model learns cattle, sheep and goats as
  animals of their own, which are never reported. These test results led to that change, so the next
  test result is slightly less independent.

**The fourth model** (`predators-livestock`: `yolo11s`, 17 animals, January 2027) also learned cattle,
sheep and goats, with more cattle at night. **It didn't fix the cows, so keep using
`coyote-american.pt`.** We stopped at epoch 54 of 60 because nothing had beaten epoch 47, and chose
confidence 0.5 on the validation photos before looking at the test photos:

| Per visit, test photos | Second model, 0.5 | Fourth model, 0.5 | Named correctly |
|---|---|---|---|
| Wolf | 90.7% | **95.8%** (113 of 118) | 83.1% |
| Bear | 28.6% | **94.0%** (79 of 84) | 94.0% |
| Fox | 85.0% | **93.8%** (75 of 80) | 78.8% |
| Coyote | 91.8% | **93.3%** (513 of 550) | 86.2% |
| Mountain lion | 77.0% | **93.0%** (93 of 100) | 85.0% |
| Raccoon | 87.3% | **91.1%** (72 of 79) | 82.3% |
| Bobcat | 81.2% | **88.8%** (71 of 80) | 71.2% |
| Skunk | 47.9% | **83.3%** (40 of 48) | 77.1% |
| Opossum | 58.0% | **80.0%** (40 of 50) | 68.0% |
| Hog | 51.3% | **79.5%** (62 of 78) | 67.9% |
| **All predators** | 79.5% | **91.4%** (1,158 of 1,267) | |
| **False alarms** | **7.7%** (37 of 481) | 17.5% (84 of 481) | |
| ...cattle at night | 9.5% (19 of 200) | 31.0% (62 of 200) | |
| ...cattle, other cameras | 3.1% (2 of 65) | 12.3% (8 of 65) | |
| ...goats / sheep | 0% / 3.4% | 0% / 0% | |
| ...dogs | 32.5% (13 of 40) | 35.0% (14 of 40) | |

- **One camera causes most of it.** The 200 night cows come from only two cameras. One has 54 false
  alarms in 100 photos (42 called hogs), the other 8 in 100. Without the first, false alarms are 7.9%,
  but the second model then has 4.7%.
- **Validation missed it again:** it showed 4.5% false alarms and 95.2% caught. Its night cattle are
  all from Washington, like most of the training ones.
- **Likely cause:** most hog photos come from NACTI, which gave us no cattle, so the model learned the
  look of those photos instead of the animal (see "Cattle from the hogs' cameras" above).
- **A higher confidence doesn't fix it.** At 0.85 it still has 9.4% false alarms and catches 74.2%, worse
  on both than the second model at 0.5.
- **Next:** the fifth model starts from this one and adds cattle from NACTI and Idaho. The test set now
  has cattle from both too, so its false alarms are also reported without them, to compare with this table.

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
- With `--target predators`, which looks for every animal on the watch list at once: how often each
  animal was **caught** (flagged as any predator, which sets off an alert) and **named correctly**.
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

## Measuring the time to an alert (`measure_latency.py`)

The design report also grades the time from detection to alert. This tool runs the real `detect.py`
loop, but plays an empty scene and then a photo of an animal, so it knows when the animal "appeared".
Every round adds an event, so use a separate backend that you stop afterwards:

```
cd backend
mvn spring-boot:run "-Dspring-boot.run.arguments=--server.port=8081 --alerts.ntfy.topic="
```

(The empty topic keeps the test events from being sent to your phone.)

```
python detection\measure_latency.py --image coyote.jpg --model detection\models\coyote-american.pt --backend http://localhost:8081
```

Seconds after the animal appears, on a laptop (Intel i7-1165G7, no GPU), January 2, 2027. Each cell
is the middle value, with the slowest round in brackets:

| Setup | Rounds | Deterrent fires | Backend has the event | Dashboard has the event |
|---|---|---|---|---|
| **`coyote-american.pt`, 640 px, as it is now** | 20 | **0.43** (0.52) | **0.45** (0.53) | **2.9** (5.4) |
| Same, dashboard asks every second | 12 | 0.51 (0.65) | 0.52 (0.67) | 1.1 (1.6) |
| Same, 320 px | 8 | 0.20 (0.28) | 0.21 (0.29) | - |
| Smaller model (`coyote.pt`), 640 px | 8 | 0.23 (0.28) | 0.25 (0.30) | - |

- **The deterrent's time is the model's time:** five frames in a row at about 85 ms each. The Pi will be
  slower, so this has to be measured again there. At 1 second per frame it would take about 5 seconds.
- **The dashboard's time is mostly waiting:** it asks for news only every 5 seconds (`POLL_MS` in
  `index.html`). [Phone alerts](../app/README.md#phone-alerts) skip that wait: in five tests, ntfy delivered
  them to a listening computer 0.04 to 0.4 seconds after the event was sent. A real phone is not measured yet.
- **The dashboard downloads too much:** each request fetches every event with its photo, 4 MB for 50
  events. Fix that before asking more often or using it over a phone's mobile data.
- **Not included:** the camera's own delay, waking up when the motion sensors fire, and the phone's
  network. Smaller images may also miss more animals, so check accuracy before using 320 px.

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

1. Train the fifth model, with cattle from NACTI and Idaho, to bring false alarms down to 5%. Then
   get photos of sheep and goats at night, best from a real farm.
2. Benchmark on the Pi 5: export the model to NCNN or ONNX, try `--imgsz 320` and run `measure_latency.py`.
3. Replace `trigger_deterrent()` with real GPIO control.
