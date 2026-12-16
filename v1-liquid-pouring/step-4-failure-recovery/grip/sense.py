"""What Arm B can feel without a camera while it pours, and a pour that does not cheat on the tube's place
in the fingers.

The feel (every 0.1 s, all things a real robot has):

    wrist force and twist   a force/torque sensor between Arm B's wrist and its gripper (the UR5e has one
                            built in); added here to the scene, in Step 4 only
    finger opening          how far apart the pads are (the gripper reports its position)
    grip force              the gripper motor's force
    arm angle               the tilt Arm B was told to make (the robot knows its own joints)
    scale                   balls in the receiver (the tray scale stands in for a real scale, as in Phase 1)

and next to it, for checking only, the simulator's truth: how far the tube has really turned and slid in the
fingers, its real tilt, the balls left in the source.

No cheat (``cheat=False``): Step 2's pour reads the tube's true place in the fingers at every step
(pour.tilt.Tilter.regrip) and aims with it. A real robot can't. Without the cheat the arm aims as if the tube
were still where Step 1b gripped it.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from lab_scene import liquid

from recovery import scene
from recovery.session import REGRIP_SHARE, Session

GRIPPER_BASE = "arm1/gripper/base_mount"


def add_wrist_sensor(spec: mujoco.MjSpec) -> None:
    """The Step 4 parts, and a force/torque sensor where Arm B's gripper meets its wrist."""
    scene.add_extras(spec)
    spec.body(GRIPPER_BASE).add_site(name="wrist_ft", pos=[0, 0, 0])
    for kind, name in (
        (mujoco.mjtSensor.mjSENS_FORCE, "wrist_force"),
        (mujoco.mjtSensor.mjSENS_TORQUE, "wrist_torque"),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="wrist_ft")


def load(path):
    """As recovery.scene.load, with the wrist sensor."""
    import json

    meta = json.loads(path.with_suffix(".json").read_text())
    from lab_scene import scene as lab

    model, truth = lab.build(meta["seed"], extras=add_wrist_sensor)
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, np.load(path.with_suffix(".npy")), scene.STATE)
    mujoco.mj_forward(model, data)
    return model, data, truth.containers, meta


class Feeling(Session):
    """The Phase 1 session with the wrist sensor, a log of what Arm B feels, and the cheat on or off."""

    def __init__(self, *args, cheat: bool = True, **kw):
        kw.setdefault("load", load)
        super().__init__(*args, **kw)
        self.cheat = cheat
        self.rows: list[dict] = []
        m = self.model
        self.finger_act = m.actuator("arm1/gripper/fingers_actuator").id
        sc = self.containers[self.source]
        self.source_full = liquid.ball_count(sc, 1.0)  # balls in a full source

    def _command(self) -> None:
        if self.cheat:
            return super()._command()
        # As Session._command, without reading the tube's true place in the fingers.
        place = self.place
        if self.faults.active("push_lip"):
            place = place + [0.0, self.faults.fault.size, 0.0]
        q_new, miss = self.tilter.solve(self.data, self.tilt_cmd, place, self.q, iterations=20)
        if miss > 2e-3:
            from pour.pour import Blocked

            raise Blocked(f"Arm B cannot reach tilt {self.tilt_cmd:.1f}")
        self.q = q_new
        self.data.ctrl[self.actuators] = self.q

    def step(self) -> None:
        super().step()
        if self.steps % self.steps_per_frame == 0:
            self.rows.append(self.feel())

    def true_tilt(self) -> float:
        """The tube's real tilt from upright, degrees (truth)."""
        z = self.data.body(self.source).xmat.reshape(3, 3)[:, 2]
        return math.degrees(math.acos(np.clip(z[2], -1, 1)))

    def feel(self) -> dict:
        d = self.data
        f = d.sensor("wrist_force").data
        t = d.sensor("wrist_torque").data
        turned, slid = self.grip()
        src = int(self.balls.inside(d, self.source).sum())
        return dict(
            t=round(d.time - self.t0, 2),
            phase=self.phase,
            tilt=round(float(self.tilt_cmd), 3),
            scale=int(self.count()),
            fx=float(f[0]),
            fy=float(f[1]),
            fz=float(f[2]),
            tx=float(t[0]),
            ty=float(t[1]),
            tz=float(t[2]),
            grip_force=float(d.actuator_force[self.finger_act]),
            gap_mm=self._finger_gap() * 1000,
            # truth, for checking only
            true_tilt=round(self.true_tilt(), 3),
            turned=round(turned, 3),
            slid_mm=round(slid * 1000, 3),
            source_balls=src,
            source_fill=round(src / self.source_full, 4),
            spilled=int(self.counts_now()["spilled"]),
            lip_mm=round(self.lip_off() * 1000, 3) if self.place is not None else None,
            fault=self.faults.started is not None and self.faults.ended is None,
        )

    def take_out(self, keep: int) -> int:
        """Before the pour: leave ``keep`` balls in the source; the rest go to the waste beaker (as
        recovery's short_source failure does)."""
        from recovery import faults

        x, y = scene.WASTE_XY
        r = scene.WASTE_RADIUS - 0.006

        def park(i: int) -> np.ndarray:
            per_row = int(2 * r / 0.0075)
            layer, k = divmod(i, per_row * per_row)
            a, b = divmod(k, per_row)
            return np.array([x - r + 0.004 + 0.0075 * a, y - r + 0.004 + 0.0075 * b, 0.012 + 0.0075 * layer])

        taken = faults.short_source(self.model, self.data, self.balls, self.source, keep, park)
        self.balls.track(self.data, self.receiver, self.source)
        return taken


__all__ = ["Feeling", "REGRIP_SHARE", "add_wrist_sensor", "load"]
