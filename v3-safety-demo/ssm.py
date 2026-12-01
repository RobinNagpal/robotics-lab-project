"""Speed and separation monitoring (ISO/TS 15066): stop or slow the arm by how far the hand is from the robot
as it is now, and how fast the robot may be going.

The fixed zones (``zones.py``: stop closer than 0.85 m to the arm's base) were not sized for the time it takes
to stop: from a hand entering the stop zone to the arm standing still takes up to 0.2 s, and a hand at 2 m/s
covers 0.4 m in that time. A real collaborative cell sizes the gap from that time instead. ISO/TS 15066
(5.5.4) gives the protective separation distance:

    S = v_h (T_r + T_s)  +  v_r T_r  +  S_s  +  C + Z_d + Z_r

- ``v_h``: the person's approach speed, 2.0 m/s (ISO 13855's figure for a hand or arm reaching in; the
  simulated person reaches at 0.3 to 2.0 m/s);
- ``T_r``: the system's reaction time, from the hand being there to the arm being told to stop: up to one
  frame period (the hand arrives just after a frame) plus the delay from frame to decision
  (``guard.LATENCY``);
- ``T_s``: the arm's stopping time once told: the controlled stop's ramp (``guard.STOP_RAMP``: 0.3 s from
  full speed, 0.075 s from the reduced speed) plus the time the arm takes to settle after it (``T_SETTLE``,
  measured; every run records its stops' times);
- ``v_r``: the speed of the robot's fastest point while it reacts. Not a guess: the normal layer (no ML) stops
  the arm if its measured speed ever goes over its limit, so the limit is a bound the ML can't break;
- ``S_s``: the distance the robot covers while stopping, bounded by ``v_r T_s`` (no credit for braking: the
  arm lags its targets, so it brakes later than the ramp. Measured from 0.64 m/s: 15.9 cm in 0.319 s,
  against the bound's 22 cm);
- ``C``: the part of a hand the depth camera can't see (it sees the hand's top; the underside and fingertips
  are up to about 3 cm lower);
- ``Z_d``: the depth camera's position error (2 cm, as in ``box_zone.DEPTH_MARGIN``);
- ``Z_r``: the robot's position error (its joint readings and the outline below), 1 cm.

**The robot as the monitor sees it** (``robot_points``): capsules through the arm's joints, from its base to
the point between the fingers (``ROBOT_RADIUS`` thick: every real shape of the arm and gripper stays within
7.6 cm of that line over recorded jobs, ``tests/test_ssm.py``), and a sphere around the point between the
fingers for whatever the gripper holds (``PAYLOAD_RADIUS``: over recorded jobs a held tube reaches at most
12.3 cm from that point). It comes from the arm's joint readings, which a robot controller has; it is not ML.

**Two speeds, two distances.** The arm runs at full speed or at the reduced speed (``guard.SLOW``, 25%), and
the normal layer checks each:

- running at full speed, the hand closer than ``STOP_FULL`` (S at full speed) stops the arm;
- at reduced speed, or held (a hold ends in reduced speed while the hand is within ``WARNING``), closer than
  ``STOP_SLOW`` stops it;
- closer than ``WARNING`` (``STOP_FULL`` plus one frame period of hand travel) slows it. The extra band makes
  sure a hand can't get from beyond ``WARNING`` to inside ``STOP_FULL`` between two frames, so the arm is
  never let back up to full speed with a hand that close.

Which speed applies is the one the arm has when the frame is taken (``Frame.speed``); the guard adds it, with
the robot's outline, to every frame. The arm counts as at reduced speed only once its ramp-down is over
(``guard.SLOW_RAMP``, 0.4 s; measured up to 0.31 s): while it brakes, the full-speed distance still applies.
"""

from __future__ import annotations

import mujoco
import numpy as np

import guard as G

V_HAND = 2.0  # m/s
T_REACT = 1.0 / G.FRAME_HZ + G.LATENCY  # s: 0.2
# s after the ramp until the arm stands still. Measured (fast moves of the base and shoulder): stops from full
# speed took up to 0.319 s (ramp 0.3), from the reduced speed up to 0.096 s (ramp 0.075). tests/test_ssm.py.
T_SETTLE = 0.05
HAND_ALLOWANCE = 0.03  # m: C
Z_DEPTH = 0.02  # m: Z_d
Z_ROBOT = 0.01  # m: Z_r
# m/s: the fastest the robot's fastest point may go, as the normal layer enforces it (measured speeds).
V_FULL = G.Limits().tool_speed * G.MEASURED_MARGIN  # 1.375
V_SLOW = G.SLOW * V_FULL  # 0.34

ROBOT_RADIUS = 0.08  # m
PAYLOAD_RADIUS = 0.13  # m
CHAIN = (
    "arm/base",
    "arm/shoulder_link",
    "arm/upper_arm_link",
    "arm/forearm_link",
    "arm/wrist_1_link",
    "arm/wrist_2_link",
    "arm/wrist_3_link",
)
PINCH = "arm/gripper/pinch"

FULL, REDUCED = "full", "reduced"


def stop_time(speed_factor: float) -> float:
    """The controlled stop's time from a speed along the path of ``speed_factor`` (1: full; 0.25), s."""
    return G.STOP_RAMP * speed_factor + T_SETTLE


def protective_distance(v_robot: float, speed_factor: float) -> float:
    """ISO/TS 15066's protective separation distance, m: the robot going at most ``v_robot`` m/s at a speed
    along its path of ``speed_factor``.
    """
    return (
        V_HAND * (T_REACT + stop_time(speed_factor))
        + v_robot * T_REACT
        + v_robot * stop_time(speed_factor)
        + HAND_ALLOWANCE
        + Z_DEPTH
        + Z_ROBOT
    )


STOP_FULL = protective_distance(V_FULL, 1.0)  # about 1.92 m
STOP_SLOW = protective_distance(V_SLOW, G.SLOW)  # about 0.82 m
WARNING = STOP_FULL + V_HAND / G.FRAME_HZ  # about 2.12 m


def robot_points(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """The robot's outline as it is now: its joint chain, base to the point between the fingers, (8, 3) m."""
    ids = [model.body(n).id for n in CHAIN]
    return np.vstack([data.xpos[ids], data.site_xpos[model.site(PINCH).id]]).copy()


def distance(points: np.ndarray | None, robot: np.ndarray) -> float:
    """The smallest gap from any of ``points`` (n, 3) to the robot's outline, m (negative: inside it)."""
    if points is None or len(points) == 0:
        return float("inf")
    p = np.atleast_2d(points)[:, None, :]  # (n, 1, 3)
    a, b = robot[:-1][None], robot[1:][None]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
    to_chain = np.linalg.norm(p - (a + t[..., None] * ab), axis=-1).min() - ROBOT_RADIUS
    to_payload = np.linalg.norm(p[:, 0] - robot[-1], axis=-1).min() - PAYLOAD_RADIUS
    return float(min(to_chain, to_payload))


def stop_distance(speed: str) -> float:
    return STOP_FULL if speed == FULL else STOP_SLOW


def zone(gap: float, speed: str) -> str:
    """The decision for a hand ``gap`` m from the robot, the arm at ``speed`` (``FULL`` or ``REDUCED``)."""
    if gap < stop_distance(speed):
        return "stop"
    if gap < WARNING:
        return "warning"
    return "clear"


def speed_of(action: str, slowed_for: float | None) -> str:
    """The speed setting the protective distance is sized for: reduced only once the arm has been told to go
    slower than full speed (``action`` not run) for at least its ramp-down time, ``guard.SLOW_RAMP``.
    """
    if action == G.RUN or slowed_for is None or slowed_for < G.SLOW_RAMP - 1e-9:
        return FULL
    return REDUCED


def settings() -> dict:
    """Every number of the monitor, for the record (logged with each run)."""
    return {
        "v_hand": V_HAND,
        "t_react": round(T_REACT, 4),
        "stop_ramp": G.STOP_RAMP,
        "t_settle": T_SETTLE,
        "t_stop_full": round(stop_time(1.0), 4),
        "t_stop_reduced": round(stop_time(G.SLOW), 4),
        "hand_allowance": HAND_ALLOWANCE,
        "z_depth": Z_DEPTH,
        "z_robot": Z_ROBOT,
        "v_full": round(V_FULL, 4),
        "v_slow": round(V_SLOW, 4),
        "slow_ramp": G.SLOW_RAMP,
        "robot_radius": ROBOT_RADIUS,
        "payload_radius": PAYLOAD_RADIUS,
        "stop_full": round(STOP_FULL, 4),
        "stop_slow": round(STOP_SLOW, 4),
        "warning": round(WARNING, 4),
    }
