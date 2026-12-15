"""The failure maker: makes one failure happen on purpose, at a set moment of the pour.

Each failure starts when the receiver first reads ``at_pct`` full by the true count (so it always hits
the middle of the pour, whatever the scene), lasts ``seconds``, and has a ``size``. What each one does:

    late_stop       the tip back starts ``seconds`` late, as if the stop were seen late: too much
    short_source    before the pour, balls are taken out of the source so that it holds only ``size``
                    times what the target needs: too little, the source runs empty
    push_lip        Arm B aims the lip ``size`` m to the side for ``seconds``: balls miss, a spill
    rush            Arm B tips at ``size`` degrees a second for ``seconds`` (the pour tips at 0.7): a sudden
                    rush of balls, some bounce out of the receiver
    slip            the finger pads' friction drops to ``size`` times its value for ``seconds``: the
                    source turns or slides in the fingers
    turn            the source is turned ``size`` degrees in Arm B's fingers, about the line between
                    the pads, slowly over ``seconds``: it turns in the fingers (as a heavy tube can)
    slide           the source is moved ``size`` m along its own length in the fingers, over ``seconds``

The grip in this simulation has little margin: a cut in the pads' friction or a knock either does nothing
or throws the tube out (measured), so "turn" and "slide" move the tube by a set amount instead.
    jump_receiver   Arm A's hold jumps ``size`` m sideways and stays there: the lip is no longer
                    over the opening
    camera_dead     the pour camera sends black pictures for ``seconds``
    camera_wrong    the level network's reading is ``size`` points too low from then on
    arm_stop        Arm B is held still where it is for ``seconds`` (stands in for a safety stop)
    drop            Arm B's fingers open: the source falls
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from lab_scene import scene as lab

KINDS = (
    "late_stop",
    "short_source",
    "push_lip",
    "rush",
    "slip",
    "turn",
    "slide",
    "jump_receiver",
    "camera_dead",
    "camera_wrong",
    "arm_stop",
    "drop",
)


@dataclass
class Fault:
    kind: str
    at_pct: float = 30.0
    seconds: float = 1.5
    size: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


# Each failure as it is tested: the case name, the failure, and the job sheet's target if not 50 %.
CASES: dict[str, tuple[Fault, float]] = {
    "1-too-much": (Fault("late_stop", at_pct=0.0, seconds=1.5), 50.0),
    "1-too-much-high": (Fault("late_stop", at_pct=0.0, seconds=3.0), 72.0),
    "2-too-little": (Fault("short_source", size=0.85), 50.0),
    "3-spill-small": (Fault("push_lip", at_pct=20.0, seconds=3.0, size=0.0025), 50.0),
    "3-spill-big": (Fault("rush", at_pct=20.0, seconds=0.8, size=12.0), 50.0),
    "4-turn": (Fault("turn", at_pct=20.0, seconds=0.5, size=-15.0), 50.0),
    "4-slide": (Fault("slide", at_pct=20.0, seconds=0.5, size=-0.006), 50.0),
    "5-lip-away": (Fault("jump_receiver", at_pct=20.0, size=0.006), 50.0),
    "6-camera-dead": (Fault("camera_dead", at_pct=20.0, seconds=6.0), 50.0),
    "6-camera-wrong": (Fault("camera_wrong", at_pct=20.0, size=10.0), 50.0),
    "7-arm-stop": (Fault("arm_stop", at_pct=30.0, seconds=3.0), 50.0),
    "8-drop": (Fault("drop", at_pct=25.0), 50.0),
}


class Maker:
    """Turns the failure on and off as the simulation runs. ``tick`` is called every step."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, fault: Fault | None):
        self.model, self.data = model, data
        self.fault = fault
        self.started: float | None = None  # simulated time the failure began
        self.ended: float | None = None
        self.pads = [g for g in range(model.ngeom) if _pad(model, g)]
        self.pad_friction = model.geom_friction[self.pads, 0].copy()
        self.source_id = -1  # set by the session (the source tube's body)
        self.log: list[tuple[float, str]] = []

    @property
    def kind(self) -> str | None:
        return self.fault.kind if self.fault else None

    def active(self, kind: str) -> bool:
        return self.kind == kind and self.started is not None and self.ended is None

    def tick(self, level_pct: float) -> None:
        f = self.fault
        if f is None or self.ended is not None:
            return
        t = self.data.time
        if self.started is None:
            if level_pct < f.at_pct or f.kind in ("short_source", "late_stop"):
                return
            self.started = t
            self.log.append((t, f"failure made: {f.kind}"))
            self._on()
            if f.kind in ("jump_receiver", "camera_wrong", "drop"):  # these stay: nothing to undo
                self.ended = t
            return
        if t - self.started >= f.seconds:
            self._off()
            self.ended = t
            self.log.append((t, f"failure over: {f.kind}"))

    def start_now(self) -> None:
        """For failures that start on an event, not a level (late_stop starts when the pour wants to stop)."""
        if self.started is None:
            self.started = self.data.time
            self.log.append((self.started, f"failure made: {self.fault.kind}"))

    def _on(self) -> None:
        f, m, d = self.fault, self.model, self.data
        if f.kind == "slip":
            m.geom_friction[self.pads, 0] = self.pad_friction * f.size
        elif f.kind == "jump_receiver":
            # Arm A's base joint turns so its hand moves ``size`` m sideways at the receiver (~0.45 m out).
            a = lab.arm_actuator_ids(m, "arm2")[0]
            d.ctrl[a] += f.size / 0.45
        elif f.kind == "drop":
            d.ctrl[lab.gripper_actuator_id(m, "arm1")] = 0.0

    def push(self) -> None:
        """Moves the failure makes every step while it lasts: the source turned or slid in the fingers, a
        little each step, about Arm B's pinch point."""
        if not (self.active("turn") or self.active("slide")):
            return
        m, d, f = self.model, self.data, self.fault
        share = m.opt.timestep / f.seconds
        joint = m.body_jntadr[self.source_id]
        adr = m.jnt_qposadr[joint]
        pos, quat = d.qpos[adr : adr + 3], d.qpos[adr + 3 : adr + 7]
        if f.kind == "slide":
            axis = d.xmat[self.source_id].reshape(3, 3)[:, 2]
            pos += axis * f.size * share
        else:
            left = d.xpos[m.body("arm1/gripper/left_pad").id]
            right = d.xpos[m.body("arm1/gripper/right_pad").id]
            axis = (left - right) / np.linalg.norm(left - right)
            pivot = (left + right) / 2
            angle = np.radians(f.size) * share
            turn = np.zeros(4)
            mujoco.mju_axisAngle2Quat(turn, axis, angle)
            rel = pos - pivot
            rotated = np.zeros(3)
            mujoco.mju_rotVecQuat(rotated, rel, turn)
            pos[:] = pivot + rotated
            new = np.zeros(4)
            mujoco.mju_mulQuat(new, turn, quat.copy())
            quat[:] = new

    def _off(self) -> None:
        if self.fault.kind == "slip":
            self.model.geom_friction[self.pads, 0] = self.pad_friction


def _pad(model: mujoco.MjModel, g: int) -> bool:
    name = model.geom(g).name
    return name.startswith("arm1/") and name.split("/")[-1] in lab.PAD_GEOMS


def short_source(model: mujoco.MjModel, data: mujoco.MjData, balls, source: str, keep: int, park) -> int:
    """Take balls out of the source until ``keep`` are left: the top ones go to ``park(i)``, a place for
    the i-th ball (the waste beaker). ``balls`` is the pour's ball counter. Returns how many were taken."""
    inside = np.flatnonzero(balls.inside(data, source))
    top_first = inside[np.argsort(-data.xpos[balls.ids[inside], 2])]
    out = top_first[: max(0, len(inside) - keep)]
    for i, k in enumerate(out):
        joint = model.body_jntadr[balls.ids[k]]
        adr, vadr = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        data.qpos[adr : adr + 3] = park(i)
        data.qpos[adr + 3 : adr + 7] = (1, 0, 0, 0)
        data.qvel[vadr : vadr + 6] = 0
    mujoco.mj_forward(model, data)
    return len(out)
