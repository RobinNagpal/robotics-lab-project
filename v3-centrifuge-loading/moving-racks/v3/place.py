"""Picking a tube from a moving rack, and putting it back with the insertion model, with v3's own arm.

    pick       above the cell (v3's checked straight move) ─► fingers open, following the cell ─► down round
               the cap, following ─► close, following ─► up out of the rack, following
    put back   above the cell ─► down, following, to the hand-over height (the tip 2.5 cm above the rack)
               ─► hold, following, 0.3 s: the wrist sensor's tare ─► **the insertion model**, 50 times a
               second, until it lets go (or the hard force limit, or 8 s) ─► open, following the rack, 0.5 s
               ─► up, following

"Following" (the reach program, written): aim at the cell's centre as the tracker sees it, moving at the
tracker's rack speed plus 5 times the remaining gap per second. Every aim, the program's and the model's,
goes through the same controller as in training (insertion/core.py: the lead for the arm's 0.2 s lag, the
limit on how fast the speed may change), then v3's inverse kinematics (motion.Arm.solve) turns it into
joint targets, fingers pointing straight down.

The model gets exactly what it got in training (core.observe): the wrist sensor in world axes, less the
tare; the pinch point and its speed; the tracker's cell centre and rack speed; its last action.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from centrifuge_scene import scene
from centrifuge_scene.racks import floor_height
from motion import GRIP_SECONDS, GRIP_SQUEEZE, HOLD_CAP, OPEN, Blocked, Held, fingers_down
from weigh import TRAVEL, grip_height

from insertion import core
from insertion.geometry import PINCH_TO_TIP, REST_Z

from .rack import held_tip_height

HANDOVER_H = 0.08  # m: the tip's height above resting when the model takes over (2.5 cm above the rack)
FOLLOW_GAIN = 5.0  # 1/s
DOWN_SPEED = 0.03  # m/s: the reach program's way down and up near the rack
TARE_SECONDS = 0.3
CLOSE_ENOUGH = 0.001  # m
# Before a pick: wait (following) until the tracker sees the rack slower than STILL_SPEED for STILL_FOR.
STILL_SPEED, STILL_FOR, STILL_WAIT = 0.002, 0.3, 10.0


@dataclass
class Placing:
    """How one put back went."""

    cell: int
    ok: bool = False
    why: str = ""
    seconds: float = 0.0  # the model's part
    peak_push_n: float = 0.0
    released_h_mm: float | None = None
    rack_moved_mm: float = 0.0  # during the model's part
    steps: list[dict] = field(default_factory=list, repr=False)


class ForceMeter:
    """The wrist sensor's force and torque in world axes, averaged over each decision."""

    def __init__(self, model, data):
        self.data = data
        self.site = model.site("arm/wrist_ft").id
        self.f_adr = model.sensor("arm/wrist_force").adr[0]
        self.t_adr = model.sensor("arm/wrist_torque").adr[0]
        self.reset()

    def reset(self):
        self.f, self.t, self.n = np.zeros(3), np.zeros(3), 0

    def physics_step(self):
        r = self.data.site_xmat[self.site].reshape(3, 3)
        self.f += r @ self.data.sensordata[self.f_adr : self.f_adr + 3]
        self.t += r @ self.data.sensordata[self.t_adr : self.t_adr + 3]
        self.n += 1

    def take(self) -> tuple[np.ndarray, np.ndarray]:
        n = max(self.n, 1)
        out = self.f / n, self.t / n
        self.reset()
        return out


class Placer:
    def __init__(self, arm, mover, tracker, meter: ForceMeter, policy, rack: str):
        self.arm, self.mover, self.tracker, self.meter = arm, mover, tracker, meter
        self.policy, self.rack = policy, rack
        self.wanted = None
        self.speed = np.zeros(3)
        self.turn = 0.0

    # --- one decision ------------------------------------------------------------------------------------

    def _tick(self, aim: np.ndarray, gripper: float | None = None) -> None:
        arm = self.arm
        q = arm.solve(aim, fingers_down(self.turn), arm.data.qpos[arm.joints].copy())
        arm.data.ctrl[arm.actuators] = q
        if gripper is not None:
            arm.data.ctrl[arm.gripper] = gripper
        arm.step(core.SUBSTEPS)

    def _start(self) -> None:
        self.wanted = self.arm.pinch()
        self.speed = np.zeros(3)

    def _program(
        self, cell: int, z_goal: float | None, gripper: float | None = None, speed_only: bool = False
    ):
        """One decision of the reach program: towards the cell (and ``z_goal``), following the rack."""
        pinch = self.arm.pinch()
        cxy, rack_speed = self.tracker.cell(cell)
        side = rack_speed + (0.0 if speed_only else FOLLOW_GAIN * (cxy - pinch[:2]))
        down = 0.0 if z_goal is None else np.clip(FOLLOW_GAIN * (z_goal - pinch[2]), -DOWN_SPEED, DOWN_SPEED)
        action = np.array(
            [*(np.clip(side / core.MAX_SIDE_SPEED, -1, 1)), down / core.MAX_DOWN_SPEED, -1.0, -1.0]
        )
        self.wanted, aim, self.speed, _ = core.controller(
            np, action, np.zeros(3), pinch, self.wanted, self.speed
        )
        self._tick(aim, gripper)
        return np.linalg.norm(cxy - pinch[:2]), (abs(z_goal - pinch[2]) if z_goal is not None else 0.0)

    def follow(
        self,
        cell: int,
        z_goal: float | None,
        seconds: float = 10.0,
        gripper: float | None = None,
        until_there: bool = True,
        speed_only: bool = False,
    ) -> None:
        """Follow the cell (to ``z_goal``) until there, or for ``seconds`` if not ``until_there``."""
        for _ in range(int(seconds / core.CONTROL_DT)):
            off, dz = self._program(cell, z_goal, gripper, speed_only)
            if until_there and off < CLOSE_ENOUGH and dz < CLOSE_ENOUGH:
                return
        if until_there:
            raise Blocked(f"could not follow cell {cell} of {self.rack}")

    # --- pick and put back -------------------------------------------------------------------------------

    def above(self, cell: int, turn: float) -> None:
        """v3's checked straight move to above the cell where the tracker sees it now."""
        xy, _ = self.tracker.cell(cell)
        self.arm.move_line(np.array([*xy, TRAVEL]), turn)
        # Turns half a circle apart are the same grip (motion.turn_between): keep the one the arm took.
        self.turn = self.arm.turn
        self._start()

    def wait_still(self, cell: int, seconds: float = STILL_WAIT) -> bool:
        """Follow the cell from above until the tracker has seen the rack still for STILL_FOR (at most
        ``seconds``). Returns whether it was still."""
        still = 0
        for _ in range(int(seconds / core.CONTROL_DT)):
            _, speed = self.tracker.cell(cell)
            still = still + 1 if np.linalg.norm(speed) < STILL_SPEED else 0
            if still * core.CONTROL_DT >= STILL_FOR:
                return True
            self._program(cell, None)
        return False

    def pick(self, cell: int, tube: int, turn: float) -> None:
        """Pick a tube from the moving rack. The open fingers have 5 mm of room each side of the cap, and the
        tracker can be 4 mm behind a rack moving 3 cm/s: closing while it moved gripped the cap off-centre
        and the tube later fell out (seeds 2 and 4, 21 Dec). So first wait over the cell for the rack to be
        still (it pauses between moves); if it moves again on the way down, the fingers follow it."""
        arm = self.arm
        self.above(cell, turn)
        self.wait_still(cell)
        self.follow(
            cell, None, GRIP_SECONDS, gripper=scene.grip_command(OPEN, squeeze=0.0), until_there=False
        )
        arm.held = None
        self.follow(cell, grip_height(floor_height()))
        self.follow(
            cell, None, GRIP_SECONDS, gripper=scene.grip_command(HOLD_CAP, GRIP_SQUEEZE), until_there=False
        )
        arm.held = Held(tube)
        self.follow(cell, TRAVEL)

    def put_back(self, cell: int, tube: int, turn: float) -> Placing:
        arm, result = self.arm, Placing(cell)
        self.above(cell, turn)
        handover = REST_Z + HANDOVER_H + PINCH_TO_TIP
        self.follow(cell, handover)
        self.follow(cell, handover, TARE_SECONDS, until_there=False)
        self.meter.reset()
        self.follow(cell, handover, TARE_SECONDS, until_there=False)
        tare_f, tare_t = self.meter.take()

        self.mover.held_tip = held_tip_height(arm.model, arm.data, tube)
        self.mover.place_script()
        start_offset = self.mover.offset.copy()
        last_action = np.zeros(core.ACTION_SIZE)
        push = np.zeros(3)
        pinch = arm.pinch()
        hand_speed = self.speed.copy()
        t0 = arm.time
        released = False
        try:
            for k in range(400):
                f, t = self.meter.take() if k else (tare_f, tare_t)
                push, twist = -(f - tare_f), -(t - tare_t)
                result.peak_push_n = max(result.peak_push_n, float(np.linalg.norm(push)))
                if np.linalg.norm(push) > core.FORCE_LIMIT:
                    result.why = f"hard force limit: {np.linalg.norm(push):.1f} N"
                    break
                cxy, rack_speed = self.tracker.cell(cell)
                obs = core.observe(
                    np, push, twist, pinch, hand_speed, self.wanted, cxy, rack_speed, last_action
                )
                action = np.clip(np.asarray(self.policy(obs), dtype=float), -1, 1)
                self.wanted, aim, self.speed, release = core.controller(
                    np, action, push, pinch, self.wanted, self.speed
                )
                result.steps.append(
                    {
                        "t": round(arm.time - t0, 2),
                        "h_mm": round(float(core.tip_height(np, pinch)) * 1000, 1),
                        "push": np.round(push, 2).tolist(),
                        "action": np.round(action, 2).tolist(),
                    }
                )
                if release:
                    released = True
                    result.released_h_mm = round(float(core.tip_height(np, pinch)) * 1000, 1)
                    break
                last_action = action
                self._tick(aim)
                new = arm.pinch()
                hand_speed, pinch = (new - pinch) / core.CONTROL_DT, new
            else:
                result.why = "8 s and not let go"
        except Blocked as e:
            result.why = f"the arm cannot follow: {e}"
        result.seconds = round(arm.time - t0, 2)
        result.rack_moved_mm = round(float(np.linalg.norm(self.mover.offset - start_offset)) * 1000, 1)

        if released:
            # Open, following the rack as the tracker sees it (the fingers are still round the cap), then up.
            self.follow(
                cell,
                None,
                0.5,
                gripper=scene.grip_command(OPEN, squeeze=0.0),
                until_there=False,
                speed_only=True,
            )
            arm.held = None
            self.follow(cell, TRAVEL)
            result.ok = True  # let go; whether the tube is seated is judged by the examiner (step1.py)
        else:
            # Stopped: back up with the tube, following, and report.
            self.follow(cell, handover)
        self.mover.held_tip = None
        self.mover.placing_done()
        return result
