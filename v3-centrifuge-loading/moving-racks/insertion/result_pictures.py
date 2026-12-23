"""Draw the pictures of docs/moving-racks/insertion-results.md (docs/moving-racks/images/results-*.png).

python -m insertion.result_pictures
"""

from __future__ import annotations

import json

import numpy as np

from .geometry import PINCH_TO_TIP, REST_Z
from .reward_pictures import GRID, INK, MINUS, OUT, PLUS, SOFT, Canvas, side_view
from .train import RUNS

MODEL, BASELINE = "#257de0", "#f47230"
RESULTS = RUNS / "full2"  # the final test on Kaggle (23 Dec 2026): eval_model.json, eval_baseline.json
GROUPS = {  # by where the tube was when the rack started to move: evaluate's names
    "never moves": "The rack never moves",
    "moving at the start": "Already moving at the start",
    "above the rack": "Above the rack",
    "tip at the top plate": "At the hole",
    "inside": "Going down inside the cell",
    "at the bottom": "At the bottom",
}


def failed(who: str) -> dict:
    """For each group: (tries, how many failed), smooth and jerky moves together."""
    tries = json.loads((RESULTS / f"eval_{who}.json").read_text())["tries"]
    rows = {g: [t["outcome"] != "seated" for t in tries if t["when"] == g] for g in GROUPS}
    return {g: (len(r), sum(r)) for g, r in rows.items()}


def test() -> None:
    """The same try for both players, and one examiner."""
    c = Canvas(1000, 400)
    c.text(24, 16, "How we compare them: the same tries, the same check", 18, bold=True)

    c.box(24, 130, 254, 300, "#f3f3f3", 8)
    c.text(139, 146, "One try", 16, bold=True, anchor="ma")
    for i, s in enumerate(("the rack moves the same way", "the same start", "the same sensor errors")):
        c.text(139, 180 + 26 * i, s, 14, SOFT, anchor="ma")
    c.text(139, 266, "4,096 different tries", 14, anchor="ma")

    for y, color, head, line in (
        (76, MODEL, "Our model", "decides the moves by itself"),
        (270, BASELINE, "The baseline", "follows rules we wrote"),
    ):
        c.box(340, y, 580, y + 84, "#f3f3f3", 8)
        c.box(340, y, 348, y + 84, color, 3)
        c.text(464, y + 18, head, 16, bold=True, anchor="ma")
        c.text(464, y + 46, line, 14, SOFT, anchor="ma")
        c.arrow(260, 215 + (-20 if y < 200 else 20), 332, y + 42, SOFT)
        c.arrow(588, y + 42, 660, 215 + (-20 if y < 200 else 20), SOFT)

    c.box(668, 60, 976, 380, "#f3f3f3", 8)
    c.text(822, 76, "The check, at the end", 16, bold=True, anchor="ma")
    up = np.array([0.0, 1.0])
    tip = np.array([0.0, REST_Z])
    view = Canvas(160, 200)
    view.box(0, 0, 160, 200, "#f3f3f3")
    side_view(view, 80, 190, 980, 0.0, tip, up, tip + up * PINCH_TO_TIP, True)
    c.img.paste(view.img, (742 * 2, 100 * 2))
    for i, s in enumerate(("at the bottom? in the centre? upright?",)):
        c.text(822, 312 + 22 * i, s, 14, SOFT, anchor="ma")
    c.text(764, 346, "yes: seated", 15, PLUS, bold=True, anchor="ma")
    c.text(886, 346, "no: failed", 15, MINUS, bold=True, anchor="ma")
    c.done().save(OUT / "results-same-test.png")


def failures() -> None:
    """Failures in 100 tries, by where the tube was when the rack started to move."""
    c = Canvas(900, 552)
    c.text(24, 16, "Failed tries out of 100 (shorter is better)", 18, bold=True)
    c.text(24, 42, "By where the tube was when the rack started to move", 14, SOFT)
    for x, color, name in ((24, MODEL, "Our model"), (130, BASELINE, "The baseline")):
        c.box(x, 74, x + 12, 86, color, 2)
        c.text(x + 18, 72, name, 13)
    left, right = 270, 820
    for v in range(0, 9, 2):
        x = left + (right - left) * v / 8
        c.line([(x, 104), (x, 504)], SOFT if v == 0 else GRID, 1)
        c.text(x, 512, str(v), 12, SOFT, anchor="ma")
    model_failed, base_failed = failed("model"), failed("baseline")
    for j, (group, name) in enumerate(GROUPS.items()):
        (tries, model), (_, base) = model_failed[group], base_failed[group]
        y = 116 + j * 66
        c.text(24, y + 6, name, 14, bold=True)
        c.text(24, y + 26, f"{tries} tries", 13, SOFT)
        for i, (n, color) in enumerate(((model, MODEL), (base, BASELINE))):
            v = 100 * n / tries
            x = left + (right - left) * v / 8
            c.box(left + 1, y + 24 * i, x, y + 24 * i + 21, color, 3)
            c.text(x + 8, y + 24 * i + 10, f"{v:.1f}", 14, INK, anchor="lm")
    c.done().save(OUT / "results-failures.png")


if __name__ == "__main__":
    test()
    failures()
