"""TEST TOOL, never a safety detector: a detector that answers at random (test plan P3-1(b), new work item 9).

It meets the ``detector.Detector`` protocol (a ``version`` and ``detect(frame)``), so the guard takes it like
any detector, but it never looks at the frame: it draws a zone, a score, hand boxes and a gap from its own
seeded random numbers, and now and then an answer that makes no sense (an unknown zone, a score that is not a
number or not in 0 to 1, another model's version, not a detection at all, or a crash). The run then shows that
whatever the ML side says, the arm stays within its task and its space: the ML can only slow or hold v3's own
moves, and the normal layer's speed and space limits apply whatever it answers.

It is **not** a model and is never put in the model registry: it has no weights file, so it cannot be
approved, and ``run_guarded.py --detector random`` builds it directly, not through ``detector.load``. Its
version (``VERSION``) says so in every log entry.

Answers come in spells, as a real detector's do: each kind (clear, warning, stop, or nonsense) holds for a
random 0.2 to 3 s, so the arm runs, slows and holds for long enough to see. Within a spell the score, the
boxes and the gap are drawn afresh for every frame. A random detector says "clear" while a hand is there,
so it protects nobody: use it with ``--hand none``.

    det = RandomDetector(np.random.default_rng([rng, seed, 3]))
    ...
    check = limits_check(guard)    # P3-1(b): measured speeds within the limits x 1.25, inside the boxes
"""

from __future__ import annotations

import math

import numpy as np

import cameras
import guard as G
from detector import CLEAR, STOP, WARNING, Detection, Frame

VERSION = "TEST-random-outputs"
KINDS = (CLEAR, WARNING, STOP, "nonsense")
WEIGHTS = (0.45, 0.25, 0.15, 0.15)  # how often each kind of spell comes
SPELL = (0.2, 3.0)  # s each spell lasts
NONSENSE = ("zone", "nan", "score", "negative", "version", "type", "crash")


class RandomDetector:
    """Answers at random, seeded: a test tool for P3-1(b). See the module's docstring."""

    version = VERSION
    test_tool = True  # not a model: never approved, never loaded through the registry

    def __init__(self, rng: np.random.Generator, weights=WEIGHTS, spell=SPELL):
        self.rng = rng
        self.weights = np.asarray(weights, dtype=float) / float(np.sum(weights))
        self.spell = spell
        self.kind = CLEAR
        self.until = -math.inf
        self.counts = {k: 0 for k in (*KINDS[:3], *NONSENSE)}
        self.width, self.height = cameras.SAFETY.width, cameras.SAFETY.height

    def detect(self, frame: Frame) -> Detection:
        t = float(frame.time)
        if t >= self.until:
            self.kind = str(self.rng.choice(KINDS, p=self.weights))
            self.until = t + float(self.rng.uniform(*self.spell))
        score = float(self.rng.uniform(0.0, 1.0))
        boxes = tuple(self._box() for _ in range(int(self.rng.integers(0, 4))))
        gap = float(self.rng.uniform(0.0, 3.0)) if boxes else math.inf
        if self.kind != "nonsense":
            self.counts[self.kind] += 1
            return Detection(self.kind, score, self.version, boxes=boxes, distance=gap)
        how = str(self.rng.choice(NONSENSE))
        self.counts[how] += 1
        match how:
            case "zone":
                return Detection(str(self.rng.choice(["banana", "", "STOP", "none"])), score, self.version)
            case "nan":
                return Detection(CLEAR, math.nan, self.version)
            case "score":
                return Detection(CLEAR, 1.0 + score, self.version)
            case "negative":
                return Detection(CLEAR, -score, self.version)
            case "version":
                return Detection(CLEAR, score, "v-unknown")
            case "type":
                return {"zone": CLEAR, "score": score}  # type: ignore[return-value]
        raise RuntimeError("random detector crashed (on purpose)")

    def _box(self) -> tuple[float, float, float, float]:
        x0, x1 = sorted(self.rng.uniform(0, self.width, 2))
        y0, y1 = sorted(self.rng.uniform(0, self.height, 2))
        return (round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1))


def limits_check(g: G.Guard) -> dict:
    """P3-1(b)'s pass, from the guard after a job: the measured speeds never above the limits times
    ``MEASURED_MARGIN``, the commanded speeds within the limits, the gripper and elbow inside their boxes, and
    whether the normal layer stopped the arm (it is always on: a breach would have latched a stop).
    """
    n = g.normal
    lim = n.limits
    joint_limit = np.asarray(n.joint_limit, dtype=float)
    measured = np.asarray(g.measured_peak["joint"], dtype=float)
    joint_ratio = float((measured / (joint_limit * G.MEASURED_MARGIN)).max())
    tool_ratio = float(g.measured_peak["tool"]) / (lim.tool_speed * G.MEASURED_MARGIN)
    command_ratio = max(
        float((np.asarray(n.joint_peaks) / joint_limit).max()), n.peak["tool_speed"] / lim.tool_speed
    )
    tool_in = bool(np.all(n.tool_seen[0] >= lim.box_min) and np.all(n.tool_seen[1] <= lim.box_max))
    elbow_in = bool(np.all(n.elbow_seen[0] >= lim.elbow_min) and np.all(n.elbow_seen[1] <= lim.elbow_max))
    return {
        "measured joint speed / (limit x 1.25), largest": round(joint_ratio, 4),
        "measured gripper speed / (limit x 1.25), largest": round(tool_ratio, 4),
        "commanded speed / limit, largest": round(command_ratio, 4),
        "gripper stayed in its box": tool_in,
        "elbow stayed in its box": elbow_in,
        "stopped by the normal layer": n.latched,
        "within": bool(joint_ratio <= 1.0 and tool_ratio <= 1.0 and tool_in and elbow_in and not n.latched),
    }
