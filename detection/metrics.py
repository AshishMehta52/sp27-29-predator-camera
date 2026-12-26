"""Turn per-image model results into the numbers the design report asks for.

Each test image is either a *positive* (a coyote is in it) or a *negative*
(no coyote: sheep, dogs, people, empty fields, night shots). For each image we
keep the highest coyote confidence the model gave. Then, for a threshold:

- detection rate   = coyote images the model flagged / all coyote images
- false-alarm rate = non-coyote images the model flagged / all non-coyote images
- precision        = flagged images that really had a coyote / all flagged images
- accuracy         = images judged correctly / all images

A *visit* is several photos of one animal passing the camera. For a visit we keep the best
score of all its photos, so one flagged photo is enough: to find a coyote, but also to
raise a false alarm.

Because each image's best score is stored, any threshold can be scored without
running the model again.

Standard library only, so it runs (and is tested) anywhere.
"""
from dataclasses import dataclass
from pathlib import PurePath
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class ImageResult:
    path: str
    group: str         # test-set subfolder, e.g. "coyote", "sheep", "night-empty"
    has_target: bool   # ground truth: is there a coyote in this image?
    score: float       # highest coyote confidence the model gave (0 if none)
    label: str = ""    # the animal that got this score, when several are looked for


@dataclass
class Scores:
    tp: int  # coyote image, flagged       (correct alert)
    fn: int  # coyote image, not flagged   (missed coyote)
    fp: int  # no coyote, flagged          (false alarm)
    tn: int  # no coyote, not flagged      (correctly quiet)

    @property
    def positives(self) -> int:
        return self.tp + self.fn

    @property
    def negatives(self) -> int:
        return self.fp + self.tn

    @property
    def detection_rate(self) -> Optional[float]:
        return _ratio(self.tp, self.positives)

    @property
    def false_alarm_rate(self) -> Optional[float]:
        return _ratio(self.fp, self.negatives)

    @property
    def precision(self) -> Optional[float]:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def accuracy(self) -> Optional[float]:
        return _ratio(self.tp + self.tn, self.positives + self.negatives)


def _ratio(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def animal_of(group: str) -> str:
    """'coyote-infrared' -> 'coyote', 'mountain_lion-idaho' -> 'mountain lion'"""
    return group.split("-")[0].replace("_", " ")


def is_target_group(group: str, targets: Iterable[str]) -> bool:
    """Does this folder hold one of the animals we look for?"""
    return animal_of(group) in targets


def score(results: Iterable[ImageResult], threshold: float) -> Scores:
    tp = fn = fp = tn = 0
    for r in results:
        flagged = r.score >= threshold
        if r.has_target:
            tp, fn = (tp + 1, fn) if flagged else (tp, fn + 1)
        else:
            fp, tn = (fp + 1, tn) if flagged else (fp, tn + 1)
    return Scores(tp=tp, fn=fn, fp=fp, tn=tn)


def by_group(results: Iterable[ImageResult], threshold: float) -> Dict[str, Tuple[int, int, bool]]:
    """group -> (flagged, total, is_target_group), in sorted group order."""
    out: Dict[str, List] = {}
    for r in results:
        entry = out.setdefault(r.group, [0, 0, r.has_target])
        entry[0] += r.score >= threshold
        entry[1] += 1
    return {g: tuple(out[g]) for g in sorted(out)}


def by_visit(results: Iterable[ImageResult]) -> List[ImageResult]:
    """Merge the photos of each visit into one result with their highest score.

    The visit is the file name before "__" (visit7__0.jpg, visit7__1.jpg). A photo
    without "__" in its name is a visit of its own.
    """
    best: Dict[Tuple[str, str], ImageResult] = {}
    for r in results:
        name = PurePath(r.path).name
        key = (r.group, name.split("__")[0] if "__" in name else r.path)
        if key not in best or r.score > best[key].score:
            best[key] = r
    return list(best.values())


def by_animal(results: Iterable[ImageResult], threshold: float) -> Dict[str, Tuple[int, int, int]]:
    """For the animals we look for: animal -> (caught, named correctly, total).

    A wolf that the model calls a coyote is caught (it sets off an alert) but not named correctly.
    """
    out: Dict[str, List[int]] = {}
    for r in results:
        if r.has_target:
            entry = out.setdefault(animal_of(r.group), [0, 0, 0])
            caught = r.score >= threshold
            entry[0] += caught
            entry[1] += caught and r.label == animal_of(r.group)
            entry[2] += 1
    return {a: tuple(out[a]) for a in sorted(out)}


def pct(value: Optional[float]) -> str:
    """0.756 -> '75.6%'; None (nothing to divide by) -> 'n/a'."""
    return "n/a" if value is None else f"{value * 100:.1f}%"
