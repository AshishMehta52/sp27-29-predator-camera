"""Which animals may become events.

The design report says the system must ignore livestock, people and other
non-threats. A farm camera sees the farm's own sheep, cows, guard dogs and
people all day, so reporting them would bury the real alerts and the farmer
would stop looking. So:

- Only labels in the watch list are reported. By default that is wild predators.
- Labels in NEVER_REPORT are refused even if someone adds them to the watch list.

Standard library only, so it runs (and is tested) anywhere.
"""
from typing import Iterable, Set, Tuple

# Wild predators of sheep, goats and poultry. A stock COCO model knows only "bear";
# the others need our own trained model. Dogs also attack sheep, but a camera can't tell
# a stray from the farm's own guard dog, so they stay in NEVER_REPORT.
DEFAULT_WATCH: Tuple[str, ...] = ("coyote", "wolf", "mountain lion", "bear", "fox", "bobcat", "raccoon", "hog",
                                  "opossum", "skunk")

# Livestock, pets, guard dogs and people: never an event.
NEVER_REPORT = frozenset({
    "person",
    "dog", "cat",
    "sheep", "lamb", "goat", "cow", "cattle", "horse", "donkey", "pig",
    "chicken", "duck", "goose", "turkey", "llama", "alpaca",
})


def parse_labels(text: str) -> Set[str]:
    """'Coyote, fox' -> {'coyote', 'fox'}"""
    return {part.strip().lower() for part in text.split(",") if part.strip()}


def watch_list(labels: Iterable[str]) -> Tuple[Set[str], Set[str]]:
    """Split requested labels into (allowed, refused)."""
    requested = {label.strip().lower() for label in labels if label.strip()}
    refused = requested & NEVER_REPORT
    return requested - refused, refused
