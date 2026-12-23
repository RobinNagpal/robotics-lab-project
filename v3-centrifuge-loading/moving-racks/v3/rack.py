"""The moving rack in v3's scene, and where the robot thinks it is.

**RackMover** slides a rack (built with ``scene.build(..., moving_racks=(rack,))``: a mocap body) through
the whole job, with the same scripts as training (insertion/core.py): between insertions a move now and then
("every few seconds"), and during each insertion a script that starts at a chosen height of the tube, as in
training, so the risky moments (the tip at the top plate, inside, letting go) come up on purpose. The rack
stays inside a box round where it was built, clear of the balance and the other rack.

**RackTracker** says where the rack is and how fast it moves, as the cameras would: a few decisions late,
with a fixed offset and noise (the errors drawn as in training). It stands in for the camera tracker, not
built yet (docs/moving-racks/plan.md); everything else uses only what it says.

Both run on every physics step through ``Hooks``, attached to v3's Arm as its ``on_step``.
"""

from __future__ import annotations

import numpy as np
from centrifuge_scene.racks import cell_centres

from insertion import core
from insertion.geometry import REST_Z

# The rack's offset from where it was built stays in this box (m): the balance is 4 cm in front of the
# sample rack (-y) and the supply rack 10 cm to its side (-x).
BOX = ((-0.03, 0.03), (-0.02, 0.04))
IDLE = (3.0, 8.0)  # s between moves while nobody is putting a tube in it


class RackMover:
    def __init__(self, model, data, rack: str, seed: int, level: float = 2.0):
        self.model, self.data, self.rack = model, data, rack
        body = model.body(rack).id
        self.mocap = int(model.body_mocapid[body])
        assert self.mocap >= 0, f"{rack} is not a moving rack: build the scene with moving_racks=({rack!r},)"
        self.home = data.mocap_pos[self.mocap].copy()
        self.base = np.zeros(2)  # the offset where the running script began
        self.rng = np.random.default_rng(seed)
        self.level = level
        self.params: dict | None = None
        self.state = core.motion_start(np)
        self.before = np.zeros(2)  # the script's offset at the last decision
        self.ticks = 0
        self.time = 0.0
        self.next_idle = self.time + self.rng.uniform(*IDLE)
        self.held_tip = None  # () -> the held tube's tip height above this rack's floor, while placing
        self.frozen = False
        self.log: list[dict] = []

    @property
    def offset(self) -> np.ndarray:
        """Where the rack is now, from where it was built (x, y), true."""
        return self.data.mocap_pos[self.mocap][:2] - self.home[:2]

    def place_script(self) -> None:
        """A script for the insertion that starts now, drawn as in training (it waits for its height)."""
        if self.frozen or self.params is not None:
            return  # a move already running carries on
        self._start(core.sample_motion_np(self.rng, self.level), "while placing")

    def placing_done(self) -> None:
        """The insertion is over: a script still waiting for its height is dropped."""
        if self.params is not None and int(self.state["phase"]) == core.WAIT:
            self.params = None
            self.next_idle = self.time + self.rng.uniform(*IDLE)

    def freeze(self) -> None:
        """No new moves after the one running."""
        self.frozen = True

    def _start(self, params: dict, why: str) -> None:
        if int(params["moves"]) == 0:
            return
        far = self.base + self.state["offset"] if self.params is not None else self.offset
        # Head back towards the middle of the box when near its edge.
        centre = np.array([np.mean(BOX[0]), np.mean(BOX[1])])
        if np.linalg.norm(far - centre) > 0.02:
            back = np.arctan2(*(centre - far)[::-1])
            params = {**params, "angles": back + self.rng.uniform(-0.6, 0.6, core.MAX_MOVES)}
        self.base = self.offset.copy()
        self.params, self.state = params, core.motion_start(np)
        self.before = np.zeros(2)
        self.log.append(
            {
                "t": round(self.time, 2),
                "why": why,
                "trigger_h": float(params["trigger_h"]),
                "moves": int(params["moves"]),
                "fastest_cm_s": round(float(params["speeds"].max()) * 100, 1),
                "jerky": bool(params["jerky"] > 0.5),
            }
        )

    def physics_step(self) -> None:
        """Called after every physics step: the rack's place for the next one."""
        dt = self.model.opt.timestep
        self.time += dt
        self.ticks += 1
        if self.ticks % core.SUBSTEPS == 0:
            self._decide()
        if self.params is not None:
            frac = (self.ticks % core.SUBSTEPS + 1) / core.SUBSTEPS
            off = self.base + self.before + (self.state["offset"] - self.before) * frac
            off = np.clip(off, [BOX[0][0], BOX[1][0]], [BOX[0][1], BOX[1][1]])
            self.data.mocap_pos[self.mocap][:2] = self.home[:2] + off

    def _decide(self) -> None:
        if self.params is None:
            if not self.frozen and self.held_tip is None and self.time >= self.next_idle:
                self._start(core.sample_motion_np(self.rng, self.level, from_start=True), "now and then")
            return
        h = self.held_tip() if self.held_tip is not None else 0.5
        self.before = self.state["offset"].copy()
        self.state = core.motion_step(np, self.params, self.state, np.array(h))
        if int(self.state["phase"]) == core.DONE:
            self.base = self.offset.copy()
            self.params = None
            self.next_idle = self.time + self.rng.uniform(*IDLE)

    @property
    def moving(self) -> bool:
        return self.params is not None and int(self.state["phase"]) in (core.MOVE, core.PAUSE)


class RackTracker:
    """Where the rack is, as the cameras would say it: late, offset and noisy (errors as in training)."""

    def __init__(self, mover: RackMover, seed: int):
        self.mover = mover
        self.rng = np.random.default_rng(seed + 7919)
        self.errors = core.sample_errors_np(self.rng)
        self.history = np.zeros((core.HISTORY, 2)) + mover.offset
        self.ticks = 0

    def physics_step(self) -> None:
        self.ticks += 1
        if self.ticks % core.SUBSTEPS == 0:
            self.history = core.push_history(np, self.history, self.mover.offset.copy())

    def seen(self) -> tuple[np.ndarray, np.ndarray]:
        """(the rack's offset from where it was built, its speed), both x and y, as the tracker says now."""
        e = self.errors
        return core.tracker_estimate(
            np,
            self.history,
            e["delay"],
            e["bias"],
            e["place_noise"] * self.rng.standard_normal(2),
            e["speed_noise"] * self.rng.standard_normal(2),
        )

    def rack_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """(where the rack's centre is, its speed), as the tracker says now."""
        off, speed = self.seen()
        return self.mover.home[:2] + off, speed

    def cell(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """(where cell ``index``'s centre is, the rack's speed), as the tracker says now."""
        xy, speed = self.rack_xy()
        return np.array(cell_centres(tuple(xy))[index]), speed


class Hooks:
    """Everything that must run after each physics step, given to v3's Arm as ``on_step``."""

    def __init__(self, *parts):
        self.parts = list(parts)

    def __call__(self, arm) -> None:
        for p in self.parts:
            p.physics_step()


def held_tip_height(model, data, tube: int, floor_z: float = 0.0):
    """() -> the true height of ``tube``'s tip above where it rests in a cell (what the rack's script
    waits for; the arm never reads it)."""
    return lambda: float(data.xpos[tube][2] - floor_z - REST_Z)
