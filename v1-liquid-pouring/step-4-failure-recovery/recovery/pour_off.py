"""Pour off: Arm A tips extra balls out of the receiver into the waste beaker, when a pour put in too many.

A pour that overshoots cannot be undone by Arm B: it can only add. Arm A, which holds the receiver, can
take balls out the way a person would: over a waste container, tip the tube until a few roll out, stand it
up again, look, and repeat. It removes a few at a time and aims for the middle of the allowed window: a
large tube 62 % full lets out 10 or more at once if it is tipped on after the first ball leaves.

    away         Arm B takes the source out of the pour and back to where Step 1b left it, still holding
                 it (putback.place.untip): beside the receiver, upright, 2 cm above its rim. The session's
                 top-up (if too many are poured off) moves in from there, as after a re-pick.
    out          Arm A takes the receiver straight down from under the source's lip, upright
    across       upright, round the source to beside the waste beaker
    tip over     tipped towards the beaker as it goes over it and down, its lip ending over its middle
    rounds       tip on in small nudges until a few balls have left the tube, back at once, wait, count (the
                 simulator's count stands in for a scale, as in the session's phase 1); again until the count
                 is in the window. The first balls leave at about 87 to 90 degrees (62 % full).
    back         the way it came, joint for joint, backwards, then a small correction to where it was

The tube is tipped about the direction Arm A's fingers point (its pinch frame's z axis, level), so the
pads hold the tube's weight by pressing, not by friction alone. Even so, held near level, a large tube
turns slowly in the fingers about the line between the pads (TURN_LIMIT): the gripper model's pads have no
grip against that turn, and with large tubes the rounds stop safely before any ball has left. With the pads
given v3's torsional friction the large tubes turn under 5 degrees and pour off (try_pour_off --pad-torsion).

Arm A is near its wrist singularity throughout (it holds the tube from the side, fingers across the arm's
plane), so the inverse kinematics (Tipper.solve) leaves the tube's turn about its own axis nearly free.

Every move is planned before it is made, the receiver held as it sits in the fingers now (putback.upright
does the same for carrying), and checked with collision tests only, no physics. The way out and the way in
start or end where the pour left things, where the two grippers may already touch lightly (medium tubes):
there no touch may get deeper (putback.place.check_leaving).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import mujoco
import numpy as np
from carry import motion
from carry.episode import RECEIVER_ARM, SOURCE_ARM
from lab_scene import scene as lab
from putback.place import PutBack, check_leaving, untip
from putback.upright import Mover, exp_rot

from . import scene

ARM = RECEIVER_ARM  # Arm A
# Where the waste beaker stands: the scene's own place, (0.66, 0.12), which works as it is (tried on four
# starts). Arm A goes round the source on the -y side and tips the receiver's top towards +x over it.
WASTE_XY = scene.WASTE_XY
# The receiver's lip, tipped over the beaker: this far above the beaker's rim, and this far short of the
# beaker's middle (towards where the tube comes from): balls leave rolling outwards.
LIP_ABOVE = 0.08  # m
LIP_SHORT = 0.012  # m
# Below the lip, the tube's bottom stays this far above the table (the tray's walls are 20 mm).
BOTTOM_CLEAR = 0.045  # m
# Degrees: tipped this far as the lip comes over the beaker. Less, the fingers come down to the beaker's rim
# (the pinch point is 3 cm below the receiver's rim).
APPROACH = 60.0
DROPS = (0.07, 0.10, 0.05)  # m: the first move, straight down from the pouring point, tried in turn
# m: then this far along y, round the source that Step 1b leaves beside the receiver (on the beaker's side),
# tried in turn. Towards -y Arm A's own wrist leads; towards +y its forearm would meet Arm B's fingers.
SIDES = (-0.06, -0.09, -0.04, 0.0)
CARRY, SLOW = 0.06, 0.03  # m/s
PIECE = 0.004  # m between solved points
# The inverse kinematics (Tipper.solve): how much a radian of the tube's axis counts against a metre of the
# rim's place, and a radian of its turn about its own axis (free, nearly); and the damping that keeps each
# step small where the arm is near a singular pose.
AXIS_WEIGHT, ROLL_WEIGHT, DAMPING = 0.05, 0.005, 1e-6
TURN_PIECE = math.radians(1.5)  # between solved points while tipping
MAX_JUMP = 0.3  # rad: the most a joint may change between two solved points
REACHED = 0.003  # m (+ 0.05 x rad): further, the arm cannot get there
CONTROL = 0.01  # s between joint targets while tipping
BACK_RATE = 80.0  # degrees per second, tipping back
BACK_BY = 6.0  # degrees: tipped back this far below where the balls flowed, between rounds
NEAR = 2.0  # degrees: the next round tips quickly to this short of where the last one flowed
QUICK_RATE = 6.0  # degrees per second, up to there (faster, a large tube turned in the fingers)
NUDGE, HOLD = 0.5, 0.5  # then tipped on this many degrees at a time, waiting this long (s) after each
# Held near level, a large receiver turns slowly in Arm A's fingers about the line between the pads: the
# gripper model's pads have no grip against turning about it (no torsional friction; v3 found the same and
# gave its pads some, v3 settings.PAD_TORSION). It reached 40 degrees within a round, and slipped out of the
# fingers twice after that. Tipped back to 30 degrees it turns most of the way back. So: past RESET_TURN
# degrees, back to RESET_TILT and wait before the next round; past TURN_LIMIT at any moment, back at once
# and the rounds end.
RESET_TURN, RESET_TILT, RESET_WAIT = 10.0, 30.0, 1.0
TURN_LIMIT = 25.0
# Degrees: no ball leaves before this; the first round tips quickly to here. A 62 % full medium tube let
# its first ball out at 88.5 degrees.
FIRST_FLOW = 78.0
MAX_TILT = 125.0  # degrees
SETTLE = 1.0  # s after tipping back, before counting
MAX_ROUNDS = 25
BATCH = 4  # the most one round aims to take out
RETURN_OK = 0.002  # m: the receiver's rim this near where it started counts as back
TIME_LIMIT = 200.0  # s of simulated time for the whole pour-off


class Blocked(RuntimeError):
    pass


class Tipper:
    """Arm A's joints that hold the receiver tipped by some angle with its lip at a point.

    As pour.tilt.Tilter does for Arm B and the source, but tipped about Arm A's fingers' direction, and with
    the grip (where the pinch point sits in the tube's frame) measured when made and on ``regrip``.
    """

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, receiver: str, height: float, radius: float
    ):
        self.model, self.receiver = model, receiver
        self.mover = Mover(model, ARM)
        self.joints = self.mover.joints
        body = data.body(receiver)
        self.R0 = body.xmat.reshape(3, 3).copy()  # the receiver as held at the pour (it leans a few degrees)
        self.b0 = body.xpos.copy()
        self.grip = self.grip0 = self.mover.grip(data, receiver)
        # Tipped about the fingers' direction, level, turned so that the tube's top goes towards the beaker.
        fingers = data.site_xmat[self.mover.site].reshape(3, 3)[:, 2].copy()
        fingers[2] = 0.0
        self.axis = fingers / np.linalg.norm(fingers)
        to_waste = np.array([WASTE_XY[0], WASTE_XY[1], 0.0]) - body.xpos * [1, 1, 0]
        if np.cross(self.axis, [0.0, 0.0, 1.0]) @ to_waste < 0:
            self.axis = -self.axis
        self.towards = np.cross(self.axis, [0.0, 0.0, 1.0])  # where the top goes, level
        # The lip: the rim's point towards where the top goes, in the tube's frame.
        out = self.R0.T @ self.towards
        out[2] = 0.0
        self.lip_local = radius * out / np.linalg.norm(out) + np.array([0.0, 0.0, height])
        self.height = height
        self.work = mujoco.MjData(model)

    def regrip(self, data: mujoco.MjData, share: float = 1.0) -> None:
        """Take where the tube sits in the fingers now, ``share`` of the way from the last estimate (as
        pour.tilt.Tilter.regrip: all at once would chase the shaking of the balls)."""
        pos, rot = self.mover.grip(data, self.receiver)
        old_pos, old_rot = self.grip
        blended = old_rot + share * (rot - old_rot)
        u, _, vt = np.linalg.svd(blended)  # back to a rotation
        self.grip = (old_pos + share * (pos - old_pos), u @ vt)

    def turned(self, data: mujoco.MjData) -> float:
        """How far the tube has turned in the fingers since pour_off began, degrees."""
        _, rot = self.mover.grip(data, self.receiver)
        return math.degrees(math.acos(np.clip((np.trace(rot @ self.grip0[1].T) - 1) / 2, -1, 1)))

    def pose(self, tilt: float, lip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The tube's bottom and frame, tipped ``tilt`` degrees with its lip at ``lip``."""
        R = exp_rot(self.axis * math.radians(tilt)) @ self.R0
        return lip - R @ self.lip_local, R

    def lip(self, data: mujoco.MjData) -> np.ndarray:
        body = data.body(self.receiver)
        return body.xpos + body.xmat.reshape(3, 3) @ self.lip_local

    def lip_of(self, bottom: np.ndarray, R: np.ndarray) -> np.ndarray:
        return bottom + R @ self.lip_local

    def solve(
        self, data: mujoco.MjData, tilt: float, lip: np.ndarray, start: np.ndarray, iterations: int = 60
    ):
        """Arm A's joints for the tilt and lip, searched from ``start``. Returns (q, miss: m + 0.05 x rad).

        What matters is where the rim's centre is and which way the tube's axis points; how far the tube is
        turned about its own axis does not (it is round), and is only weakly held to the plan. Fully held,
        as putback.upright.Mover.solve does, this pose is near the UR5e's wrist singularity (Arm A holds the
        tube from the side, its fingers across the arm's plane: the first and last wrist joints are almost
        parallel), and a degree of turn in the fingers can need a joint to swing by more than a radian.
        """
        b, R = self.pose(tilt, lip)
        pos, rot = self.grip
        goal_site = R @ rot
        goal_rim = b + R @ [0.0, 0.0, self.height]
        axis = R[:, 2]
        along = np.outer(axis, axis)
        across = np.eye(3) - along
        m, w = self.model, self.work
        w.qpos[:] = data.qpos
        w.qpos[self.joints] = start
        body = m.site_bodyid[self.mover.site]
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        quat, rv = np.zeros(4), np.zeros(3)
        for _ in range(iterations):
            mujoco.mj_kinematics(m, w)
            mujoco.mj_comPos(m, w)
            site_p, site_R = w.site_xpos[self.mover.site], w.site_xmat[self.mover.site].reshape(3, 3)
            tube_R = site_R @ rot.T
            rim_now = site_p - tube_R @ pos + tube_R @ [0.0, 0.0, self.height]
            mujoco.mju_mat2Quat(quat, (goal_site @ site_R.T).flatten())
            mujoco.mju_quat2Vel(rv, quat, 1.0)
            turn = np.concatenate([AXIS_WEIGHT * (across @ rv), ROLL_WEIGHT * (along @ rv)])
            err = np.concatenate([goal_rim - rim_now, turn])
            if np.linalg.norm(err[:6]) < 2e-5:
                break
            mujoco.mj_jac(m, w, jacp, jacr, rim_now, body)
            J = np.vstack([jacp, AXIS_WEIGHT * across @ jacr, ROLL_WEIGHT * along @ jacr])[:, self.mover.dofs]
            step = J.T @ np.linalg.solve(J @ J.T + DAMPING * np.eye(9), err)
            w.qpos[self.joints] += step * min(1.0, 0.2 / max(np.abs(step).max(), 1e-12))
        mujoco.mj_kinematics(m, w)
        q = w.qpos[self.joints].copy()
        site_p, site_R = w.site_xpos[self.mover.site], w.site_xmat[self.mover.site].reshape(3, 3)
        tube_R = site_R @ rot.T
        rim_now = site_p - tube_R @ pos + tube_R @ [0.0, 0.0, self.height]
        off_axis = math.acos(np.clip(tube_R[:, 2] @ axis, -1, 1))
        miss = float(np.linalg.norm(goal_rim - rim_now)) + 0.05 * off_axis
        if np.any(q < self.mover.limits[:, 0]) or np.any(q > self.mover.limits[:, 1]):
            miss = math.inf
        return q, miss

    def path(
        self,
        data: mujoco.MjData,
        q: np.ndarray,
        a: tuple[float, np.ndarray],
        b: tuple[float, np.ndarray],
        pieces: int = 1,
    ) -> list[np.ndarray]:
        """Joints every few mm and 1.5 degrees (and in at least ``pieces``) from (tilt, lip) ``a`` to ``b``,
        from joints ``q``."""
        (t0, l0), (t1, l1) = a, b
        n = max(
            pieces,
            math.ceil(np.linalg.norm(l1 - l0) / PIECE),
            math.ceil(abs(math.radians(t1 - t0)) / TURN_PIECE),
        )
        out = []
        for i in range(1, n + 1):
            s = i / n
            q_new, miss = self.solve(data, t0 + (t1 - t0) * s, l0 + (l1 - l0) * s, q)
            if miss > REACHED:
                raise Blocked(f"Arm A cannot hold the receiver at {t0 + (t1 - t0) * s:.0f} degrees there")
            if np.abs(q_new - q).max() > MAX_JUMP:
                raise Blocked(f"Arm A would have to swing a joint by {np.abs(q_new - q).max():.1f} rad")
            out.append(q_new)
            q = q_new
        return out

    def held(self) -> motion.Held:
        """The tube relative to the pinch point, for carry.motion's collision checks."""
        return PutBack._held(self.grip)


def pour_off(sim: dict, target: int, window: int, step: Callable[[], None]) -> dict:
    """Tip balls out of the receiver into the waste beaker until it holds at most ``target + window``,
    aiming for ``target``; then bring the receiver back to where it was at the pouring point.

    ``sim`` is what the pour left (model, data, containers, meta, balls, and for Arm B tilter, tilt and
    move_in). ``step()`` makes one simulation step with whatever the caller watches or films; every step
    made here goes through it. Returns a report; ``ok`` is True when the count ends inside the window
    and the receiver is back. A blocked plan gives ``ok`` False and ``failure`` (never raises), the arms
    left where they stopped.
    """
    model, data = sim["model"], sim["data"]
    receiver, source = sim["meta"]["receiver"], sim["meta"]["source"]
    c = sim["containers"][receiver]
    balls = sim["balls"]
    t0, wall = data.time, time.time()
    log: list[tuple[float, str]] = []
    report: dict = {"ok": False, "failure": None, "stage": None, "rounds": 0, "log": log}

    def say(message: str) -> None:
        log.append((round(data.time - t0, 2), message))

    def inside() -> np.ndarray:
        return balls.inside(data, receiver) & balls.mine

    arms = ArmsWatch(model, data, receiver, source)

    def tick() -> None:
        step()
        arms.look()
        if data.time - t0 > TIME_LIMIT:
            raise Blocked("time limit")

    def mark(stage: str) -> None:
        report["stage"] = stage
        say(stage)

    tipper = Tipper(model, data, receiver, c.height, c.radius)
    rim0 = rim(data, receiver, c.height)
    first = inside()
    n0 = int(first.sum())
    report["start_count"] = n0
    actuators = lab.arm_actuator_ids(model, ARM)
    sag = data.ctrl[actuators] - data.qpos[tipper.joints]  # the joints sit this far behind their targets
    planner = motion.Planner(model)
    tilt = 0.0
    lip_start = tipper.lip(data)
    place = np.array([WASTE_XY[0], WASTE_XY[1], scene.WASTE_HEIGHT + LIP_ABOVE]) - LIP_SHORT * tipper.towards
    arm_b_moved = False
    try:
        mark("away")
        untip(sim, tick)
        # Arm B is where Step 1b left it: a later untip (Step 3's put back) only lifts it from here, and a
        # top-up plans its way in afresh (recovery.session.move_in).
        sim["tilt"] = 0.0
        sim["move_in"] = [data.qpos[lab.arm_joint_ids(model, SOURCE_ARM)].copy()]
        arm_b_moved = True
        mark("out")
        q_start = data.qpos[tipper.joints].copy()
        route, (down, across, over) = plan_route(model, data, tipper, receiver, lip_start, place)
        follow(model, data, down, CARRY * 0.5, tick, sag)
        mark("across")
        follow(model, data, across, CARRY, tick, sag)
        mark("tip over")
        follow(model, data, over, SLOW, tick, sag)
        tilt = approach_tilt(tipper, place)
        say(f"over the beaker at {tilt:.0f} degrees; down, aside, height: {np.round(route, 3).tolist()}")

        mark("rounds")
        tilt = rounds(model, data, tipper, place, tilt, target, window, inside, tick, sag, report, say)

        mark("back")
        # The way it came, joint for joint, backwards: it was clear, and the receiver has only moved a few
        # millimetres in the fingers since. Checked again with the tube where it sits now.
        tipper.regrip(data)
        held = held_named(tipper, receiver)
        q = data.qpos[tipper.joints].copy()
        n_up = max(2, math.ceil(np.abs(over[-1] - q).max() / 0.02))
        up = [q + (over[-1] - q) * i / n_up for i in range(1, n_up + 1)]
        up += over[::-1][1:]
        planner.check(data, ARM, up, held)
        follow(model, data, up, SLOW, tick, sag)
        tilt = 0.0
        back = across[::-1][1:] + [down[-1]]
        planner.check(data, ARM, back, held)
        follow(model, data, back, CARRY, tick, sag)
        way_in = down[::-1][1:] + [q_start]
        check_arriving(model, data, tipper, receiver, way_in)
        follow(model, data, way_in, CARRY * 0.5, tick, sag)
        settle(model, 0.5, tick)
        # Back in the same pose, the receiver is off by what it moved in the fingers (and the arm sags a
        # little less with a lighter tube): corrected by what is measured, up to twice.
        for _ in range(2):
            miss = rim(data, receiver, c.height) - rim0
            if np.linalg.norm(miss) <= RETURN_OK / 2:
                break
            tipper.regrip(data)
            q = data.qpos[tipper.joints].copy()
            # In small pieces: the tube's lean is set right too, and near the wrist singularity a few
            # millimetres can need a large turn of a wrist joint.
            fix = tipper.path(data, q, (0.0, tipper.lip(data)), (0.0, tipper.lip(data) - miss), pieces=20)
            check_arriving(model, data, tipper, receiver, fix)
            follow(model, data, fix, SLOW * 0.5, tick, sag)
            settle(model, 0.5, tick)
        report["stage"] = None
    except (Blocked, motion.Blocked) as e:
        report["failure"] = f"{report['stage']}: {e}"
        say(f"blocked: {e}")
    now = inside()
    left = first & ~now
    waste = scene.in_waste(data, balls.ids)
    n = int(now.sum())
    back_mm = float(np.linalg.norm(rim(data, receiver, c.height) - rim0)) * 1000
    report.update(
        {
            "final_count": n,
            "target": target,
            "window": window,
            "in_window": abs(n - target) <= window,
            "too_few": n < target - window,
            "removed": n0 - n,
            "into_waste": int((left & waste).sum()),
            "spilled": int((left & ~waste).sum()),
            "receiver_back_mm": round(back_mm, 2),
            "receiver_lean_deg": round(lean_of(data, receiver), 1),
            "arm_b_moved": arm_b_moved,
            "arms_touched": arms.touched,
            "sim_seconds": round(data.time - t0, 1),
            "wall_seconds": round(time.time() - wall, 1),
        }
    )
    report["ok"] = bool(report["failure"] is None and report["in_window"] and back_mm <= RETURN_OK * 1000)
    if report["failure"] is None and not report["ok"]:
        if report.get("turned_stop"):
            report["failure"] = (
                f"stopped with {n} balls (window {target - window} to {target + window}): the receiver "
                f"turned {TURN_LIMIT:.0f} degrees in Arm A's fingers"
            )
        elif not report["in_window"]:
            report["failure"] = f"ended with {n} balls, window {target - window} to {target + window}"
        else:
            report["failure"] = f"the receiver ended {back_mm:.1f} mm from where it was"

    return report


class Turned(Exception):
    """The receiver has turned in Arm A's fingers past TURN_LIMIT."""


def rounds(model, data, tipper, place, tilt, target, window, inside, tick, sag, report, say) -> float:
    """Tip, back, wait, count, until the count is in the window, nearer its middle if a round is small
    enough to risk. Returns the tilt it ends at.

    Each round tips quickly to just short of where the last one's balls left, then on in small nudges,
    waiting after each, until a few balls have left; then back at once. Tipped on steadily, a medium tube
    let out 1 to 12 balls a round; in nudges, mostly 2 to 6.

    Near level, the receiver turns slowly in Arm A's fingers (see TURN_LIMIT). If it has turned RESET_TURN,
    it is tipped back before the next round, to let it turn back; if it turns TURN_LIMIT at any moment, it
    is tipped back at once and the rounds end. Following the turn instead, by aiming with where the tube
    sits in the fingers now (as Arm B does in the pour), made it turn further: to 86 degrees.
    """
    actuators = lab.arm_actuator_ids(model, ARM)
    per_control = round(CONTROL / model.opt.timestep)
    q = data.qpos[tipper.joints].copy()
    flowed = FIRST_FLOW + NEAR  # where the last round's first ball left: the next tips quickly to near it
    after = 0  # balls that left after tipping back began, last round
    last = 0  # balls the last round took out
    n = int(inside().sum())
    watch_turn = True

    def tip_to(goal: float, rate: float, until=None) -> bool:
        nonlocal tilt, q
        while abs(goal - tilt) > 1e-6:
            if until is not None and until():
                return True
            tilt += float(np.clip(goal - tilt, -rate * CONTROL, rate * CONTROL))
            q_new, miss = tipper.solve(data, tilt, place, q, iterations=20)
            if miss > 2 * REACHED:
                raise Blocked(f"Arm A cannot hold the receiver at {tilt:.1f} degrees")
            q = q_new
            data.ctrl[actuators] = q + sag
            wait(CONTROL)
        return until is not None and until()

    def wait(seconds: float, until=None) -> bool:
        for _ in range(max(1, round(seconds / CONTROL))):
            if until is not None and until():
                return True
            for _ in range(per_control):
                tick()
            turned = tipper.turned(data)
            report["turned_deg"] = max(report.get("turned_deg", 0.0), round(turned, 1))
            if watch_turn and turned > TURN_LIMIT:
                raise Turned(f"{turned:.0f}")
        return until is not None and until()

    def more() -> bool:
        if n > target + window:
            return True
        # In the window but on its high side: one more round only if one like the last cannot go below it.
        return n > target + window // 2 and n - last >= target - window + 1

    try:
        while more():
            if report["rounds"] >= MAX_ROUNDS:
                raise Blocked(f"still {n} balls after {MAX_ROUNDS} rounds")
            if tipper.turned(data) > RESET_TURN:
                turned = tipper.turned(data)
                tip_to(min(tilt, RESET_TILT), QUICK_RATE)
                wait(RESET_WAIT)
                now = tipper.turned(data)
                say(f"turned {turned:.0f} degrees in the fingers: back to {RESET_TILT:.0f}, now {now:.0f}")
            report["rounds"] += 1
            start = inside()
            # Out before tipping back: half of what is still to go (a few at most), less what came out after
            # tipping back began last time (the balls already rolling to the lip still leave).
            aim = max(1, min(BATCH, (n - target + 1) // 2) - after)

            def out(start=start) -> int:
                return int((start & ~inside()).sum())

            def enough(aim=aim) -> bool:
                return out() >= aim

            if tilt < flowed - NEAR:
                tip_to(flowed - NEAR, QUICK_RATE, until=enough)
            while not enough():
                if tilt >= MAX_TILT:
                    raise Blocked(f"no ball left the receiver tipped to {MAX_TILT:.0f} degrees")
                if tip_to(min(tilt + NUDGE, MAX_TILT), QUICK_RATE, until=enough) or wait(HOLD, until=enough):
                    break
            at = flowed = tilt
            before_back = out()
            tip_to(at - BACK_BY, BACK_RATE)
            wait(SETTLE)
            n_new = int(inside().sum())
            last = n - n_new
            after = max(0, last - before_back)
            say(f"round {report['rounds']}: back at {at:.1f} degrees, {last} out ({after} after), {n_new} in")
            n = n_new
            if n < target - window:
                say(f"too few: {n}, window {target - window} to {target + window}")
                break
    except Turned as e:
        watch_turn = False
        report["turned_stop"] = True
        say(f"stopped: the receiver turned {e} degrees in the fingers; tipped back")
        tip_to(min(tilt, RESET_TILT), BACK_RATE)
        wait(SETTLE)
    return tilt


def way_points(lip: np.ndarray, place: np.ndarray, drop: float, side: float, height: float) -> list:
    """The receiver's lip, upright, from the pouring point to beside the beaker: straight down by ``drop``,
    ``side`` along y (round the source, which Step 1b leaves beside the receiver on the beaker's side), then
    across at ``height`` to level with the beaker (a large tube, upright, would not clear its rim over it).
    From there it is tipped over the beaker as it goes."""
    low = lip - [0, 0, drop]
    aside = low + [0, side, 0]
    return [lip, low, aside, np.array([place[0], aside[1], height])]


def lines(data, tipper: Tipper, q, points: list, held: motion.Held, planner: motion.Planner) -> list:
    """Joints along straight lines through ``points`` (the lip's, upright), each line checked."""
    out: list[np.ndarray] = []
    for a, b in zip(points[:-1], points[1:], strict=True):
        if np.linalg.norm(b - a) < 1e-6:
            continue
        path = tipper.path(data, q, (0.0, a), (0.0, b))
        planner.check(data, ARM, path, held)
        out += path
        q = path[-1]
    return out


def plan_route(model, data, tipper: Tipper, receiver: str, lip: np.ndarray, place: np.ndarray):
    """The first way to the beaker whose every move is clear: straight down (checked as leaving the pour:
    no touch may get deeper), aside, across, over the beaker, then tipped over it, and the whole range the
    rounds may tip through. Planned whole before the arm moves. Returns ((drop, side, height), (down,
    across, tip over) joint paths)."""
    planner = motion.Planner(model)
    held = held_named(tipper, receiver)
    approach = approach_tilt(tipper, place)
    q0 = data.qpos[tipper.joints].copy()
    reasons = []
    for drop in DROPS:
        try:
            down = tipper.path(data, q0, (0.0, lip), (0.0, lip - [0, 0, drop]))
            check_leaving(model, data, ARM, receiver, down)
        except (Blocked, motion.Blocked) as e:
            reasons.append(f"down {drop * 100:.0f} cm: {e}")
            continue
        for side in SIDES:
            for height in (lip[2] - drop, lip[2] - drop - 0.03):
                points = way_points(lip, place, drop, side, height)
                try:
                    across = lines(data, tipper, down[-1], points[1:], held, planner)
                    over = tipper.path(data, across[-1], (0.0, points[-1]), (approach, place))
                    planner.check(data, ARM, over, held)
                    tipping = tipper.path(data, over[-1], (approach, place), (MAX_TILT, place))
                    planner.check(data, ARM, tipping, held)
                except (Blocked, motion.Blocked) as e:
                    reasons.append(f"down {drop:.2f}, aside {side:.2f}, at {height:.2f} m: {e}")
                    continue
                return (drop, side, height), (down, across, over)
    raise Blocked(f"no clear way to the beaker: {len(reasons)} tried, e.g. {reasons[:3]}")


def check_arriving(model, data, tipper: Tipper, receiver: str, path: list[np.ndarray]) -> None:
    """The way back up to the pouring point, checked as a way out from there backwards: the grippers may
    touch at the end (they may have touched lightly at the pour), never deeper than they did there."""
    work = mujoco.MjData(model)
    work.qpos[:] = data.qpos
    work.qpos[tipper.joints] = path[-1]
    mujoco.mj_kinematics(model, work)
    # The receiver where it will be at the end of the path, as the fingers hold it now.
    site = model.site(lab.pinch_site(ARM)).id
    held = motion.grab(data, ARM, receiver)
    mat = work.site_xmat[site].reshape(3, 3)
    adr = model.jnt_qposadr[model.body(receiver).jntadr[0]]
    work.qpos[adr : adr + 3] = work.site_xpos[site] + mat @ held.pos
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (mat @ held.mat).ravel())
    work.qpos[adr + 3 : adr + 7] = quat
    mujoco.mj_kinematics(model, work)
    backwards = [*reversed(path[:-1]), data.qpos[tipper.joints].copy()]
    check_leaving(model, work, ARM, receiver, backwards)


def approach_tilt(tipper: Tipper, place: np.ndarray) -> float:
    """How far the receiver is tipped when its lip arrives over the beaker, where the rounds start from:
    APPROACH, or more if the tube's bottom would come nearer the table than BOTTOM_CLEAR."""
    room = place[2] - BOTTOM_CLEAR
    if room >= tipper.height:
        return APPROACH
    return max(APPROACH, math.degrees(math.acos(room / tipper.height)))


def held_named(tipper: Tipper, receiver: str) -> motion.Held:
    held = tipper.held()
    held.name = receiver
    return held


def follow(model, data, path, speed, tick, sag) -> None:
    """carry.motion.follow, with the targets set ahead by how far the joints sit behind them under load."""
    for _ in motion.follow(model, data, ARM, [q + sag for q in path], speed):
        tick()


def settle(model, seconds: float, tick) -> None:
    for _ in range(round(seconds / model.opt.timestep)):
        tick()


def rim(data: mujoco.MjData, name: str, height: float) -> np.ndarray:
    body = data.body(name)
    return body.xpos + body.xmat.reshape(3, 3)[:, 2] * height


def lean_of(data: mujoco.MjData, name: str) -> float:
    return math.degrees(math.acos(np.clip(data.body(name).xmat.reshape(3, 3)[2, 2], -1, 1)))


class ArmsWatch:
    """Notes any touch between Arm B (or its source) and Arm A (or its receiver), every 10 steps, apart from
    what already touched when pour_off began (the grippers may end a pour with medium tubes touching)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, receiver: str, source: str):
        self.model, self.data = model, data
        names = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
        self.a = np.array([n.startswith(f"{ARM}/") or n == receiver for n in names])
        self.b = np.array([n.startswith(f"{SOURCE_ARM}/") or n == source for n in names])
        self.names = names
        self.t0 = data.time
        self.steps = 0
        self.at_start = set(self._pairs())
        self.touched: dict[str, float] = {}

    def _pairs(self) -> list[str]:
        n = self.data.ncon
        g1, g2 = self.data.contact.geom1[:n].copy(), self.data.contact.geom2[:n].copy()
        real = (g1 >= 0) & (g1 < len(self.names)) & (g2 >= 0) & (g2 < len(self.names))
        g1, g2 = g1[real], g2[real]
        hit = (self.a[g1] & self.b[g2]) | (self.a[g2] & self.b[g1])
        pairs = zip(g1[hit], g2[hit], strict=True)
        return [" - ".join(sorted((self.names[x], self.names[y]))) for x, y in pairs]

    def look(self) -> None:
        self.steps += 1
        if self.steps % 10:
            return
        for pair in self._pairs():
            if pair not in self.at_start:
                self.touched.setdefault(pair, round(self.data.time - self.t0, 2))
