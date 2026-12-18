"""Pick the source again: Arm B puts it back in its cell and takes it afresh, then comes back to pour.

Used when the source has turned or slid in Arm B's fingers during a pour. A tube that has moved in the
fingers cannot be set right in the air: the fingers only hold it where it now sits. Standing it in its
cell lets it settle upright on its own, and a new pick takes it as a fresh tube, with the hold the grasp
network chooses for it.

    pour left it    the source tipped back to about 70 degrees beside the receiver (no balls flow
                    below about 81 degrees, so it still holds the rest)
    put back        Step 3: lift it out of the pour, back along the pour's way in, upright, into its own
                    cell, let go, Arm B home (putback.place.untip and PutBack)
    look            Step 1b: Arm B's wrist camera looks straight down at the cell, and the grasp network
                    chooses a direction and a height; the whole pick and carry is planned ahead
    pick and carry  Step 1b's own script for the source arm: in, close, lift, park behind the source rack,
                    to the waiting spot, in beside the receiver ("in place")
    ready           a new Tilter for the new hold, and the pour's way in planned (pour.move_in_path),
                    with the lip a few millimetres higher if Arm B would touch Arm A's fingers (LIP_RAISES)

Arm A holds the receiver at the pouring point the whole time; nothing here moves it. Step 1b's source
script waits for Arm A's "ready" before it comes in: Arm A has been ready all along, so the message is
given at the start.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import mujoco
import numpy as np
from carry import episode, look, motion
from carry.episode import RECEIVER_ARM, SOURCE_ARM, Choice
from carry.perceive import Tube
from grasp import side
from grasp.net import GraspNet
from lab_scene import scene as lab
from pour import pour
from pour.tilt import ARM, Tilter
from putback.place import PutBack, untip
from putback.upright import lean
from putback.workflow import options, where

from pick.watch import Checked

# s of simulated time the pick and carry may take: Step 1b's limit for a whole episode, both arms.
PICK_LIMIT = episode.TIME_LIMIT
# Let go in its cell, the tube rocks a little before it stands still; the camera looks once it has.
SETTLE = 0.3  # s
# If the pour's way in touches Arm A's fingers, the lip's place is raised by this much (m), smallest first.
# The receiver slides slowly down in Arm A's fingers while it is held (about 3 mm in the minute a re-pick
# takes, measured on seed151_size150), and the new hold need not sit as deep in Arm B's fingers as the old
# one: both bring the two grippers closer at the pour, where with medium tubes they already nearly touch.
# A few millimetres higher, the balls still land in the receiver.
LIP_RAISES = (0.0, 0.002, 0.004, 0.006, 0.008)


class Failed(RuntimeError):
    """A recovery step could not be planned or did not finish."""


def again(sim: dict, seen: dict, step: Callable[[], None], net: GraspNet | None = None) -> dict:
    """Put the source back in its cell and pick it again, ending where Step 1b ends, ready to pour.

    ``sim`` is what pour.run left (model, data, containers, meta, balls, tilter, move_in), the source
    tipped back beside the receiver. ``seen`` is Step 0's table as Step 1b saw it (putback.workflow.step0):
    where the racks and cells are, and which tube was picked. ``step()`` makes one simulation step, with
    whatever the caller watches or films; every step made here goes through it. ``net`` is the grasp
    network (loaded from Step 1b's weights if not given).

    On success ``sim`` is ready for another pour from where Step 1b ends: ``tilter`` for the new hold,
    ``tilt`` 0, ``lip_start``, and the pour's way in already planned (``move_in``, ``place``, as pour.run
    keeps them), which ``pour_more`` follows. Returns a short report; ``ok`` False with ``failure`` and
    ``stage`` if a plan was blocked or a move did not finish. The arms are then left where they stopped.
    """
    model, data = sim["model"], sim["data"]
    source, receiver = sim["meta"]["source"], sim["meta"]["receiver"]
    containers = sim["containers"]
    t0, wall = data.time, time.time()
    rh = containers[receiver].height
    rim0 = _rim(data, receiver, rh)
    rim_in_fingers0 = _in_fingers(data, RECEIVER_ARM, receiver, rh)
    pinch_a0 = motion.pinch(data, RECEIVER_ARM)
    balls0 = sim["balls"].count(data, receiver, source)
    report: dict = {"ok": False, "failure": None, "stage": None, "log": []}
    times: dict[str, float] = {}
    co = None
    put = PutBack(model, data, seen["table"].tallest_rim, step)

    def mark(stage: str) -> None:
        report["stage"] = stage
        report["log"].append((round(data.time, 2), SOURCE_ARM, stage))  # simulated time, as Steps 1b, 3 log

    try:
        mark("take out of the pour")
        untip(sim, step)
        mark("put back")
        to_source, _ = options(seen["table"], seen["picked"], data.body(f"{RECEIVER_ARM}/base").xpos)
        plan = put.plan(SOURCE_ARM, source, to_source)
        put.run(SOURCE_ARM, source, plan)
        for _ in range(round(SETTLE / model.opt.timestep)):
            step()
        times["put_back"] = data.time - t0
        at = where(data, source, "source_rack")  # for the report only: the arm does not see this
        report["put_back"] = {"cell": plan.cell, "own_cell": plan.cell == to_source[0][0], **at}

        mark("look")
        picked = seen["picked"]
        # The tube stands where it was put: look there, as Step 1b looks at a tube Step 0 found.
        tube = Tube(np.array(plan.bottom[:2]), picked.top, picked.size, liquid=True, rack="source_rack")
        # Step 1b's pick with the pick check on (pick.watch): a tube not in the fingers stops the pick (R27).
        co = Checked(model, data, None, net if net is not None else episode.load_net())
        co.containers = containers
        co.table = seen["table"]
        grasp = None
        camera = look.Camera(model, data)
        try:
            for transfer in transfers(co.table.tallest_rim):
                co.transfer = transfer
                co.cache.clear()
                grasp = co.grasp_of(camera, tube, SOURCE_ARM, "source")
                if grasp is not None:
                    break
        finally:
            camera.close()
        if grasp is None:
            raise Failed("the grasp network found no hold the arm can pick and carry")
        report["transfer_m"] = round(co.transfer, 3)
        if co.truth_name(grasp.xy) != source:
            raise Failed(f"the camera found {co.truth_name(grasp.xy)} at the cell, not {source}")
        report["grip"] = {
            # A short tube is held 2 cm above the rack whatever is asked (grasp.side.grip_height).
            "below_rim_cm": round((grasp.top - side.grip_height(grasp.top, grasp.below)) * 100, 1),
            "direction_deg": round(math.degrees(grasp.direction), 1),
            "score": round(float(grasp.score), 3),
        }

        mark("pick and carry")
        co.say(RECEIVER_ARM, "ready")  # Arm A has held the receiver still at the pouring point all along
        script = co.source_script(Choice(None, tube, None, grasp), source)
        limit = data.time + PICK_LIMIT
        while "in place" not in co.flags:
            next(script)
            step()
            if data.time > limit:
                raise Failed("the pick and carry took too long")
            if not np.isfinite(data.qpos).all():
                raise Failed("simulation blew up")
        times["pick_and_carry"] = data.time - t0 - times["put_back"]

        mark("ready to pour")
        c = containers[source]
        tilter = Tilter(model, data, source, c.height, c.radius)
        sim.update(tilter=tilter, tilt=0.0, lip_start=tilter.lip(data, source))
        path, place, raised = move_in(tilter, data, source, receiver, containers[receiver].height)
        report["lip_raised_mm"] = round(raised * 1000, 1)
        sim["place"] = place
        sim["move_in"] = [data.qpos[tilter.joints].copy(), *path]
        report["ok"] = True
        report["stage"] = None
    except (motion.Blocked, pour.Blocked, Failed) as e:
        report["failure"] = f"{report['stage']}: {e}"
    held = _held(model, data, SOURCE_ARM, source)
    slid = np.linalg.norm(_in_fingers(data, RECEIVER_ARM, receiver, rh) - rim_in_fingers0)
    arm_a = np.linalg.norm(motion.pinch(data, RECEIVER_ARM) - pinch_a0)
    balls1 = sim["balls"].count(data, receiver, source)
    report.update(
        {
            "source_held": held,
            "source_lean_deg": round(lean(data, source), 1),
            "meet_distance_mm": round(getattr(co, "meet_distance", math.nan) * 1000, 1),
            "balls_before": balls0,
            "balls_after": balls1,
            "balls_lost": balls0["source"] - balls1["source"],
            # How far the receiver's rim moved, how much of that is Arm A's fingers moving (pushed by
            # something), and how much the receiver sliding in them on its own.
            "receiver_moved_mm": round(float(np.linalg.norm(_rim(data, receiver, rh) - rim0)) * 1000, 1),
            "arm_a_fingers_moved_mm": round(float(arm_a) * 1000, 2),
            "receiver_slid_in_fingers_mm": round(float(slid) * 1000, 1),
            "sim_seconds": {k: round(v, 1) for k, v in {**times, "total": data.time - t0}.items()},
            "wall_seconds": round(time.time() - wall, 1),
        }
    )
    report["log"] = sorted(report["log"] + put.log + (co.log if co else []))
    return report


def pour_more(sim: dict, step: Callable[[], None], balls: int = 5) -> dict:
    """A short pour with the hold ``again`` left: in along the planned way, tip until about ``balls``
    more have landed in the receiver, back to 70 degrees, settle.

    The same moves as the programmed pour (pour.run), read by the true count, kept short: to show that the
    new hold pours, not to fill to a level: a large tube's first gush alone can be 10 or more balls.
    Leaves ``sim["tilt"]`` at 70, as a pour does, so that ``again`` or Step 3 can follow on.
    """
    model, data, tilter = sim["model"], sim["data"], sim["tilter"]
    source, receiver = sim["meta"]["source"], sim["meta"]["receiver"]
    count = sim["balls"].count
    t0 = data.time
    before = count(data, receiver, source)
    for _ in motion.follow(model, data, ARM, sim["move_in"][1:], speed=0.08):
        step()
    actuators = lab.arm_actuator_ids(model, ARM)
    q = data.ctrl[actuators].copy()
    tilt = pour.MOVE_IN_TILT
    per_control = round(pour.CONTROL / model.opt.timestep)
    first_flow = None

    def tip(goal: float, rate: float, until: Callable[[], bool] | None = None) -> None:
        nonlocal tilt, q
        while abs(goal - tilt) > 1e-6 and not (until and until()):
            tilt += float(np.clip(goal - tilt, -rate * pour.CONTROL, rate * pour.CONTROL))
            tilter.regrip(data, source, pour.REGRIP_SHARE)
            q_new, miss = tilter.solve(data, tilt, sim["place"], q, iterations=20)
            if miss > 2e-3:
                raise pour.Blocked(f"Arm B cannot reach tilt {tilt:.1f}")
            q = q_new
            data.ctrl[actuators] = q
            for _ in range(per_control):
                step()

    landed = lambda: count(data, receiver, source)["receiver"] - before["receiver"]  # noqa: E731
    failure = None
    try:
        tip(pour.MAX_TILT, pour.FIND_RATE, until=lambda: landed() > 0)
        first_flow = tilt
        # The balls already falling as it tips back still land: stop one or two short.
        tip(pour.MAX_TILT, pour.POUR_RATE, until=lambda: landed() >= balls - 1)
        stopped = tilt
        tip(pour.REST_TILT, pour.BACK_RATE)
        for _ in range(round(pour.SETTLE / model.opt.timestep)):
            step()
    except pour.Blocked as e:
        failure = str(e)
        stopped = tilt
    sim["tilt"] = tilt
    after = count(data, receiver, source)
    return {
        "failure": failure,
        "flow_at_deg": None if first_flow is None else round(first_flow, 1),
        "stopped_at_deg": round(stopped, 1),
        "landed": after["receiver"] - before["receiver"],
        "spilled": after["spilled"] + after["air"] - before["spilled"] - before["air"],
        "turned_deg": round(tilter.turned(data, source), 1),
        "sim_seconds": round(data.time - t0, 1),
    }


def transfers(tallest_rim: float) -> list[float]:
    """The heights Arm B's empty hand may cross the table at on its way to the tube, best first.

    Step 1b's own height first (grasp.side.TRANSFER, 45 cm), then the lowest its rule allows: the pinch
    point EMPTY_CLEARANCE (12 cm) above the tallest rim. In Step 1b Arm A waits at home while Arm B picks;
    here it holds the receiver at the pouring point, its forearm high over the middle of the table, and
    on seed153_size200 every hold the network liked crossed it at 45 cm; lower, the arm passes under it.
    """
    first = max(side.TRANSFER, tallest_rim + episode.EMPTY_CLEARANCE)
    lowest = tallest_rim + episode.EMPTY_CLEARANCE
    return [first] if lowest >= first - 1e-6 else [first, lowest]


def move_in(
    tilter: Tilter, data, source: str, receiver: str, rec_height: float
) -> tuple[list, np.ndarray, float]:
    """The pour's way in (pour.move_in_path), with the lip's place raised by the least of LIP_RAISES that
    keeps Arm B clear of Arm A. Returns (path, place, how much it was raised, m)."""
    problem = None
    for up in LIP_RAISES:
        saved = pour.LIP_UP
        pour.LIP_UP = saved + up  # move_in_path reads it when it is called
        try:
            path, place = pour.move_in_path(tilter, data, source, receiver, rec_height)
        except pour.Blocked as e:
            problem = e
            continue
        finally:
            pour.LIP_UP = saved
        return path, place, up
    raise problem


def _in_fingers(data: mujoco.MjData, arm: str, tube: str, height: float) -> np.ndarray:
    """Where the tube's rim is in the frame of the arm's pinch point."""
    site = data.site(lab.pinch_site(arm))
    return site.xmat.reshape(3, 3).T @ (_rim(data, tube, height) - site.xpos)


def _rim(data: mujoco.MjData, name: str, height: float) -> np.ndarray:
    body = data.body(name)
    return body.xpos + body.xmat.reshape(3, 3)[:, 2] * height


def _held(model: mujoco.MjModel, data: mujoco.MjData, arm: str, tube: str) -> bool:
    """Is the tube between the arm's fingers: touching the left finger and the right one (for grading)."""
    touching = set()
    tube_id = model.body(tube).id
    for c in data.contact[: data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if tube_id in (b1, b2):
            other = model.body(b2 if b1 == tube_id else b1).name
            for finger in ("left", "right"):
                if other.startswith(f"{arm}/gripper/{finger}_"):
                    touching.add(finger)
    return touching == {"left", "right"}
