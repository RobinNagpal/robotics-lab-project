"""What training and the v3 run share, written once: the controller, the observation, the rack's motion and
the tracker's errors.

Every function takes ``xp``: ``numpy`` in the v3 run (insertion/policy.py, v3/place.py), ``jax.numpy`` in
training (insertion/env.py). The same lines of code turn the model's action into a hand target and the
sensor readings into the model's input in both places, so a model trained here is used in v3 exactly as it
was trained.

Words (as in docs/moving-racks/plan.md):

- **pinch point**: the point between the finger pads; the arm program moves it. The tube hangs straight
  under it, its tip PINCH_TO_TIP lower.
- **height** ``h``: the tip's height above where it rests in its cell (0 = seated). Above the top plate:
  h > TOP_PLATE_H (5.5 cm).
- **push** and **twist**: the force and torque the world puts on the hand (through the tube), from the wrist
  sensor, with what it reads with the hand holding still (the tare: the gripper's and tube's weight) taken
  off. World frame.
- **slot**: the cell's centre, seen from above.
"""

from __future__ import annotations

import numpy as np

from .geometry import PINCH_TO_TIP, REST_Z

# --- timing -------------------------------------------------------------------------------------------------

PHYSICS_DT = 0.001  # s, as v3's scene
SUBSTEPS = 20  # physics steps per decision
CONTROL_DT = PHYSICS_DT * SUBSTEPS  # 0.02 s: the model decides 50 times a second

# --- the controller (fixed, not learned) --------------------------------------------------------------------

MAX_SIDE_SPEED = 0.04  # m/s the model may ask for sideways (the rack moves at most 0.03)
MAX_DOWN_SPEED = 0.03  # m/s up or down
# Softness: at softness 1 the hand moves sideways with the push at COMPLY m/s per newton (a 1 N push: 1 cm/s).
COMPLY = 0.01
# v3's arm follows its joint targets about 0.2 s late (its joints' position gains: kp 2000, kv 400, measured
# on the arm: a 2 mm step is 62 % done after 0.2 s). Aiming LEAD ahead along the asked-for speed cancels it.
LEAD = 0.2
WINDUP = (
    0.004  # m: the wanted pinch place stays within this of the real one (a held-back hand cannot run away)
)
# m/s^2: how fast the asked-for speed may change. With the lead, a sudden 2 cm/s change would jump the aim by
# 4 mm and jolt the hand: about 1.5 N of false push on the wrist sensor (the gripper's own weight
# accelerating). At 0.5 m/s^2 a change to 3 cm/s takes 60 ms, and the false push stays under about 0.6 N.
ACCEL = 0.5
RELEASE_AT = 0.5  # the release output above this: let go
# "Let go" works only with the tip this low (its height from the pinch point, which the arm knows); higher up
# the fingers ignore it. Not learned, like the force limit. Without it a fresh model, whose outputs are
# random at first, let go 1 decision in 5 and dropped the tube within 5 decisions of every try (dropping =
# letting go more than 5 mm up, env.RELEASE_MAX_H): it never got low enough to learn anything, and learned
# to let go at once (Kaggle, 22 Dec: every try 1 decision long after 10 M steps).
RELEASE_GATE = 0.004
FORCE_LIMIT = 8.0  # N: the hard limit. Over it the insertion stops at once. Not learned.

# --- observation scales ----------------------------------------------------------------------------------

PUSH_SCALE = 5.0  # N
TWIST_SCALE = 0.5  # N m
H_SCALE = 0.05  # m
OFFSET_SCALE = 0.005  # m
SPEED_SCALE = 0.03  # m/s
ACTION_SIZE = 5  # side x, side y, up/down, softness, release
OBS_SIZE = 22
PRIVILEGED_EXTRA = 11

# --- the rack's motion --------------------------------------------------------------------------------------

MAX_MOVES = 3
RAMP = 0.15  # m/s^2: a smooth move reaches 3 cm/s in 0.2 s; a jerky one starts at full speed at once
MAX_DISPLACEMENT = 0.05  # m: the rack stays within 5 cm of where it was ("a few cm")
WAIT, MOVE, PAUSE, DONE = 0, 1, 2, 3

# --- the tracker (where the rack is, from the cameras) ------------------------------------------------------

HISTORY = 12  # decisions of rack places kept, for the delay


def controller(xp, action, push, pinch, wanted, last_speed):
    """The model's action to the next place to aim the pinch point at.

    ``action``: 5 numbers in -1..1: sideways speed (x, y), up/down speed, softness (-1 stiff, 1 soft),
    release.
    ``push``: the push on the hand (N, world). ``pinch``: where the pinch point is. ``wanted``: where the
    controller wanted it last time (it starts at ``pinch``). ``last_speed``: the speed it asked for last time
    (it starts at the hand's speed).
    Returns (wanted, aim, speed, release): aim is what the arm is told (``wanted`` plus the lead); release
    only with the tip within RELEASE_GATE of resting.
    """
    side = action[..., 0:2] * MAX_SIDE_SPEED
    soft = (action[..., 3:4] + 1.0) / 2.0
    side = side + soft * COMPLY * push[..., 0:2]
    speed = xp.concatenate([side, action[..., 2:3] * MAX_DOWN_SPEED], axis=-1)
    speed = last_speed + xp.clip(speed - last_speed, -ACCEL * CONTROL_DT, ACCEL * CONTROL_DT)
    wanted = wanted + speed * CONTROL_DT
    wanted = pinch + xp.clip(wanted - pinch, -WINDUP, WINDUP)
    aim = wanted + LEAD * speed
    release = (action[..., 4] > RELEASE_AT) & (tip_height(xp, pinch) <= RELEASE_GATE)
    return wanted, aim, speed, release


def tip_height(xp, pinch, rack_floor_z=0.0):
    """The tip's height above where it rests in its cell, from the pinch point (the tube hangs under it)."""
    return pinch[..., 2] - PINCH_TO_TIP - (rack_floor_z + REST_Z)


def observe(xp, push, twist, pinch, hand_speed, wanted, slot_seen, rack_speed_seen, last_action, floor_z=0.0):
    """The model's input: 22 numbers, scaled to about -1..1. Only what a real robot has.

    ``slot_seen``, ``rack_speed_seen``: the tracker's (late, noisy) slot centre and rack speed, x and y.
    ``floor_z``: the table's height under the rack (0 in both the training scene and v3).
    """
    h = tip_height(xp, pinch, floor_z)
    offset = slot_seen - pinch[..., 0:2]  # the slot's centre, from the tip (straight under the pinch point)
    return xp.concatenate(
        [
            xp.clip(push / PUSH_SCALE, -3.0, 3.0),
            xp.clip(twist / TWIST_SCALE, -3.0, 3.0),
            (h / H_SCALE)[..., None],
            xp.clip(offset / OFFSET_SCALE, -4.0, 4.0),
            xp.clip(rack_speed_seen / SPEED_SCALE, -3.0, 3.0),
            xp.clip(hand_speed / SPEED_SCALE, -3.0, 3.0),
            xp.clip((wanted - pinch) / OFFSET_SCALE, -2.0, 2.0),
            last_action,
        ],
        axis=-1,
    )


# --- the rack's motion --------------------------------------------------------------------------------------


def motion_start(xp, batch_shape=()):
    """The motion's state at the start: waiting, nothing moved."""
    z = xp.zeros(batch_shape)
    return {
        "phase": z.astype("int32") + WAIT,
        "timer": z,
        "done_moves": z.astype("int32"),
        "speed": xp.zeros((*batch_shape, 2)),
        "offset": xp.zeros((*batch_shape, 2)),
    }


def _pick(xp, values, index):
    """values[..., index] for a batch of indices (one-hot, so it works under jax.vmap and in numpy)."""
    one_hot = xp.arange(values.shape[-1]) == index[..., None]
    return xp.sum(xp.where(one_hot, values, 0.0), axis=-1)


def motion_step(xp, params, state, h):
    """One decision's worth of the rack's motion. ``params`` (from ``sample_motion``):

    trigger_h  the rack starts moving once the tip is lower than this (1.0: from the start; -1.0: never)
    moves      how many moves (0 to 3)
    speeds, angles, durations, pauses   one per move
    jerky      1: each move starts and stops at full speed at once; 0: smoothly (RAMP)
    """
    dt = CONTROL_DT
    phase, timer, done = state["phase"], state["timer"], state["done_moves"]
    start = (phase == WAIT) & (h <= params["trigger_h"]) & (params["moves"] > 0)
    phase = xp.where(start, MOVE, phase)
    timer = xp.where(start, 0.0, timer)

    k = xp.minimum(done, MAX_MOVES - 1)
    speed_k = _pick(xp, params["speeds"], k)
    angle_k = _pick(xp, params["angles"], k)
    duration_k = _pick(xp, params["durations"], k)
    pause_k = _pick(xp, params["pauses"], k)

    moving = phase == MOVE
    target = xp.stack([xp.cos(angle_k), xp.sin(angle_k)], axis=-1) * speed_k[..., None]
    target = xp.where(moving[..., None], target, 0.0)
    timer = xp.where((phase == MOVE) | (phase == PAUSE), timer + dt, timer)
    end_move = moving & (timer >= duration_k)
    phase = xp.where(end_move, PAUSE, phase)
    done = xp.where(end_move, done + 1, done)
    timer = xp.where(end_move, 0.0, timer)
    end_pause = (phase == PAUSE) & (timer >= pause_k)
    more = done < params["moves"]
    phase = xp.where(end_pause & more, MOVE, xp.where(end_pause, DONE, phase))
    timer = xp.where(end_pause, 0.0, timer)

    jerky = params["jerky"][..., None] > 0.5
    step = xp.clip(target - state["speed"], -RAMP * dt, RAMP * dt)
    speed = xp.where(jerky, target, state["speed"] + step)
    offset = state["offset"] + speed * dt
    too_far = xp.linalg.norm(offset, axis=-1, keepdims=True) > MAX_DISPLACEMENT
    offset = xp.where(too_far, state["offset"], offset)
    speed = xp.where(too_far, 0.0, speed)
    return {"phase": phase, "timer": timer, "done_moves": done, "speed": speed, "offset": offset}


def motion_ranges(level: float) -> dict:
    """How hard the rack's motion is, by training stage. ``level`` 0: the rack never moves; 1: slow and
    smooth; 2: everything (up to 3 cm/s, jerky moves, moves at any height)."""
    if level <= 0:
        return {"p_move": 0.0, "max_speed": 0.0, "p_jerky": 0.0}
    if level <= 1:
        return {"p_move": 0.7, "max_speed": 0.012, "p_jerky": 0.0}
    return {"p_move": 0.85, "max_speed": 0.03, "p_jerky": 0.3}


# Where the rack starts moving (the tip's height when it starts), and how often: the risky heights (the tip at
# the top plate, just inside, at the bottom) come up on purpose, not by luck. -> docs: "Covering every case".
TRIGGER_BANDS = (
    (1.0, 1.0, 0.15),  # already moving when the insertion starts
    (0.060, 0.085, 0.15),  # above the rack
    (0.050, 0.060, 0.25),  # the tip at the top plate: the riskiest
    (0.010, 0.050, 0.25),  # inside
    (-0.005, 0.010, 0.20),  # at the bottom, while letting go
)


# One move's speed, length and the pause after it (s); the slowest move (m/s).
MIN_SPEED = 0.003
MOVE_SECONDS = (0.2, 1.5)
PAUSE_SECONDS = (0.1, 1.0)

# The tracker's and the wrist sensor's errors, drawn once per try: ranges (low, high).
ERRORS = {
    "delay": (1, 8),  # decisions late (integer, high not included): 0.02 to 0.14 s
    "bias": (-0.0007, 0.0007),  # m, per axis
    "place_noise": (0.0001, 0.0008),  # m
    "speed_noise": (0.001, 0.004),  # m/s
    "push_bias": (-0.2, 0.2),  # N, per axis
    "push_noise": (0.02, 0.15),  # N
    "twist_bias": (-0.01, 0.01),  # N m, per axis
    "twist_noise": (0.002, 0.01),  # N m
}


def sample_motion_np(rng, level: float, from_start: bool = False) -> dict:
    """The rack's script for one try, in NumPy (env.sample_motion draws the same in JAX). ``from_start``: it
    starts moving at once (between insertions, in the v3 run)."""
    r = motion_ranges(level)
    moving = rng.uniform() < r["p_move"] or from_start
    weights = np.array([b[2] for b in TRIGGER_BANDS])
    lo, hi, _ = TRIGGER_BANDS[rng.choice(len(TRIGGER_BANDS), p=weights / weights.sum())]
    trigger = 1.0 if from_start else (lo + (hi - lo) * rng.uniform() if moving else -1.0)
    top = max(r["max_speed"], MIN_SPEED + 1e-4)
    return {
        "trigger_h": np.array(trigger),
        "moves": np.array(int(rng.integers(1, MAX_MOVES + 1)) if moving else 0),
        "speeds": rng.uniform(MIN_SPEED, top, MAX_MOVES),
        "angles": rng.uniform(0, 2 * np.pi, MAX_MOVES),
        "durations": rng.uniform(*MOVE_SECONDS, MAX_MOVES),
        "pauses": rng.uniform(*PAUSE_SECONDS, MAX_MOVES),
        "jerky": np.array(float(rng.uniform() < r["p_jerky"])),
    }


def sample_errors_np(rng) -> dict:
    """The tracker's and the wrist sensor's errors, in NumPy (env.sample_errors draws the same in JAX)."""
    e = ERRORS
    return {
        "delay": np.array(int(rng.integers(*e["delay"]))),
        "bias": rng.uniform(*e["bias"], 2),
        "place_noise": rng.uniform(*e["place_noise"]),
        "speed_noise": rng.uniform(*e["speed_noise"]),
        "push_bias": rng.uniform(*e["push_bias"], 3),
        "push_noise": rng.uniform(*e["push_noise"]),
        "twist_bias": rng.uniform(*e["twist_bias"], 3),
        "twist_noise": rng.uniform(*e["twist_noise"]),
    }


def tracker_estimate(xp, history, delay, bias, noise_place, noise_speed):
    """The tracker's slot centre and rack speed: ``delay`` decisions late, with a fixed ``bias`` and noise.

    ``history``: the rack's true offsets, newest first (HISTORY of them). ``delay``: an integer 0..HISTORY-3.
    Returns (offset seen, speed seen), both (..., 2). The caller adds the cell's place.
    """
    idx = xp.arange(history.shape[-2])
    now = xp.sum(xp.where((idx == delay[..., None])[..., None], history, 0.0), axis=-2)
    before = xp.sum(xp.where((idx == (delay + 2)[..., None])[..., None], history, 0.0), axis=-2)
    seen = now + bias + noise_place
    speed = (now - before) / (2 * CONTROL_DT) + noise_speed
    return seen, speed


def push_history(xp, history, offset):
    """Add the newest true offset to the front of ``history``, dropping the oldest."""
    return xp.concatenate([offset[..., None, :], history[..., :-1, :]], axis=-2)
