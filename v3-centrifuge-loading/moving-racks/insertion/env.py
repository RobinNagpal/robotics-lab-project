"""The training environment: one try = one insertion, from 1 to 4 cm above the rack until the tube is let go
(or something goes wrong), while the rack may slide at any moment. Runs thousands of tries at once on a GPU
(MJX), for Brax's PPO (train.py).

One decision (50 a second):

1. the model's action goes through the controller (core.controller): the hand's aim;
2. 20 physics steps of 1 ms, the rack sliding along its script (core.motion_step) all the while;
3. the wrist sensor's average over those 20 ms, minus what it read in the first decision (the tare), plus
   the sensor's offset and noise: the push and twist;
4. the tracker's slot centre and rack speed: late, offset and noisy (core.tracker_estimate);
5. the model's input (core.observe), the points (below), and whether the try has ended.

The points (reward), per decision:

    + 30 per metre the tip goes down (+0.03 per mm; about +2.4 over a whole insertion)
    - 0.01 per 2 mm the tip is off the slot's centre (at most 3 times that), while it is above the top
      plate (line up first)
    - 0.01 per newton of push over 1 N
    - 0.01 per 0.05 rad (3 degrees) the tube leans
    - 0.005 every decision (finish)

and once, when it ends:

    + 20   let go, and 0.5 s later the tube rests in its seat (tip within 3 mm of resting, within 2.5 mm of
           the cell's centre, leaning under 3 degrees)
    - 3    let go, and it does not
    - 10   let go more than 5 mm above resting (dropped: the controller's RELEASE_GATE now prevents it), or
           the push passed the hard limit (core.FORCE_LIMIT), or the push along the tube passed the grip's
           limit (it would slip in v3's fingers), or the tube leans over 8 degrees, or it went far off
    - 5    8 s and not let go

Why these sizes (the first ones failed: Kaggle, 22 Dec). Training values points with a discount
(train.DISCOUNT, 0.995: a point 1 s later is worth 0.9 now). The ending must outweigh what the small points
add up to over a whole try: with the first sizes (per decision 10 times these, + 10 / - 5 / - 2 at the end,
discount 0.99), even the programmed baseline, seating 64 of 64, scored -2.3 with the discount, a model that
hovered -4.2, and letting go at once -5.1: hardly worse than a perfect insertion, so the model took it.
Now: ending in a failure is the worst thing a model can do, hovering is next, and seating is far ahead
(measured: see docs/moving-racks/built.md).

The rack's motion, the tracker's errors and the sensor's noise are drawn afresh for every try (info), and
the physics per copy of the environment (randomize): friction, the tube's weight, the hand's stiffness, lag
and inertia, the grip's tilt spring.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

from . import core, scene
from .geometry import PINCH_TO_TIP, REST_Z, TOP_PLATE_H

EPISODE = 400  # decisions: 8 s
START_H = (
    0.065,
    0.095,
)  # m: the tip's height above resting when the insertion takes over (1 to 4 cm above the rack)
START_OFF = 0.002  # m: the reach program leaves the tip up to this far off the slot's centre
RELEASE_WAIT = 25  # decisions (0.5 s) after letting go: the gripper opens, then the tube is judged
# Letting go higher than this above resting is dropping the tube (v3's Step 1 lets go 2 mm above): a failure.
# Without it, the first models learned to let go 7 cm up and let the tube fall into its cell.
RELEASE_MAX_H = 0.005
SEATED_H, SEATED_OFF, SEATED_TILT = 0.003, 0.0025, math.radians(3.0)
TILT_LIMIT = math.radians(8.0)
GRIP_LIMIT = (3.0, 5.0)  # N: the push along the tube that would make it slip in v3's fingers
BASE = 0.2  # m: the hand's slides start at this height (scene.build)

W_PROGRESS, W_ALIGN, W_FORCE, W_TILT, W_TIME = 30.0, 0.01, 0.01, 0.01, 0.005
R_SEATED, R_NOT_SEATED, R_FAIL, R_TIMEOUT = 20.0, -3.0, -10.0, -5.0

METRICS = (
    "seated",
    "not_seated",
    "dropped",
    "over_force",
    "slipped",
    "leaned",
    "went_off",
    "timeout",
    "peak_push",
)


def sample_motion(key, level: float) -> dict:
    """The rack's script for one try (see core.motion_step; core.sample_motion_np draws the same in NumPy)."""
    r = core.motion_ranges(level)
    k = jax.random.split(key, 9)
    moves_at_all = jax.random.uniform(k[0]) < r["p_move"]
    bands = jnp.array([b[:2] for b in core.TRIGGER_BANDS])
    weights = jnp.array([b[2] for b in core.TRIGGER_BANDS])
    band = jax.random.choice(k[1], len(core.TRIGGER_BANDS), p=weights / weights.sum())
    lo, hi = bands[band]
    trigger = jnp.where(moves_at_all, lo + (hi - lo) * jax.random.uniform(k[2]), -1.0)
    top = max(r["max_speed"], core.MIN_SPEED + 1e-4)
    n = core.MAX_MOVES
    return {
        "trigger_h": trigger,
        "moves": jnp.where(moves_at_all, jax.random.randint(k[3], (), 1, n + 1), 0),
        "speeds": jax.random.uniform(k[4], (n,), minval=core.MIN_SPEED, maxval=top),
        "angles": jax.random.uniform(k[5], (n,), maxval=2 * math.pi),
        "durations": jax.random.uniform(k[6], (n,), minval=core.MOVE_SECONDS[0], maxval=core.MOVE_SECONDS[1]),
        "pauses": jax.random.uniform(k[7], (n,), minval=core.PAUSE_SECONDS[0], maxval=core.PAUSE_SECONDS[1]),
        "jerky": (jax.random.uniform(k[8]) < r["p_jerky"]).astype(jnp.float32),
    }


def sample_errors(key) -> dict:
    """The tracker's and the wrist sensor's errors for one try (core.ERRORS; NumPy: core.sample_errors_np)."""
    e = core.ERRORS
    k = jax.random.split(key, 8)

    def u(i, name, shape=()):
        return jax.random.uniform(k[i], shape, minval=e[name][0], maxval=e[name][1])

    return {
        "delay": jax.random.randint(k[0], (), *e["delay"]),
        "bias": u(1, "bias", (2,)),
        "place_noise": u(2, "place_noise"),
        "speed_noise": u(3, "speed_noise"),
        "push_bias": u(4, "push_bias", (3,)),
        "push_noise": u(5, "push_noise"),
        "twist_bias": u(6, "twist_bias", (3,)),
        "twist_noise": u(7, "twist_noise"),
    }


class Insertion(Env):
    """Brax environment. ``level``: how hard the rack's motion is (core.motion_ranges)."""

    def __init__(self, level: float = 2.0):
        self.level = level
        self.model = scene.build(BASE)
        self.sys = mjx.put_model(self.model)
        m = self.model
        self._hand = np.array([m.joint(f"hand_{a}").qposadr[0] for a in "xyz"])
        self._hand_v = np.array([m.joint(f"hand_{a}").dofadr[0] for a in "xyz"])
        self._tilt = np.array([m.joint(f"grip_tilt_{a}").qposadr[0] for a in "xy"])
        self._tube = m.joint("tube").qposadr[0]
        self._tube_v = m.joint("tube").dofadr[0]
        self._pinch = m.site("pinch").id
        self._tip = m.site("tip").id
        self._tube_body = m.body("tube").id
        self._gripper = m.body("gripper").id
        self._carrier = m.body("carrier").id

    # --- Brax's interface -----------------------------------------------------------------------------------

    @property
    def observation_size(self):
        return {"state": (core.OBS_SIZE,), "privileged_state": (core.OBS_SIZE + core.PRIVILEGED_EXTRA,)}

    @property
    def action_size(self) -> int:
        return core.ACTION_SIZE

    @property
    def backend(self) -> str:
        return "mjx"

    def reset(self, rng: jax.Array) -> State:
        k = jax.random.split(rng, 7)
        motion = sample_motion(k[0], self.level)
        errors = sample_errors(k[1])
        h0 = jax.random.uniform(k[2], minval=START_H[0], maxval=START_H[1])
        off = jax.random.uniform(k[3], (2,), minval=-START_OFF, maxval=START_OFF)
        grip_limit = jax.random.uniform(k[4], minval=GRIP_LIMIT[0], maxval=GRIP_LIMIT[1])

        # Already moving when the insertion takes over: the rack at its first move's speed, and the hand and
        # tube moving with it (the reach program was following it).
        moving = motion["trigger_h"] >= 1.0
        state = core.motion_start(jnp)
        speed0 = jnp.stack([jnp.cos(motion["angles"][0]), jnp.sin(motion["angles"][0])]) * motion["speeds"][0]
        speed0 = jnp.where(moving, speed0, 0.0)
        state = {**state, "phase": jnp.where(moving, core.MOVE, core.WAIT), "speed": speed0}

        pinch = jnp.array([off[0], off[1], h0 + PINCH_TO_TIP + REST_Z])
        d = mjx.make_data(self.sys)
        qpos = d.qpos.at[self._hand].set(pinch - jnp.array([0.0, 0.0, BASE]))
        qpos = qpos.at[self._tube : self._tube + 3].set(pinch - jnp.array([0.0, 0.0, PINCH_TO_TIP]))
        qpos = qpos.at[self._tube + 3 : self._tube + 7].set(jnp.array([1.0, 0, 0, 0]))
        v3 = jnp.concatenate([speed0, jnp.zeros(1)])
        qvel = d.qvel.at[self._hand_v].set(v3).at[self._tube_v : self._tube_v + 3].set(v3)
        d = d.replace(qpos=qpos, qvel=qvel, ctrl=pinch - jnp.array([0.0, 0.0, BASE]))
        d = mjx.forward(self.sys, d)

        history = -speed0[None, :] * core.CONTROL_DT * jnp.arange(core.HISTORY)[:, None]
        info = {
            "rng": k[5],
            "motion_params": motion,
            "motion": state,
            "errors": errors,
            "history": history,
            "wanted": pinch,
            "last_action": jnp.zeros(core.ACTION_SIZE),
            "push": jnp.zeros(3),
            "speed": v3,
            "tare_f": jnp.array([0.0, 0.0, self._hanging_weight()]),
            "tare_t": jnp.zeros(3),
            "t": jnp.zeros((), jnp.int32),
            "released": jnp.zeros((), bool),
            "release_timer": jnp.zeros((), jnp.int32),
            "grip_limit": grip_limit,
            "h": h0,
            "peak": jnp.zeros(()),
        }
        seen, speed_seen = core.tracker_estimate(jnp, history, errors["delay"], errors["bias"], 0.0, 0.0)
        obs = self._observe(info, pinch, jnp.zeros(3), jnp.zeros(3), v3, seen, speed_seen, d)
        metrics = {name: jnp.zeros(()) for name in METRICS}
        return State(d, obs, jnp.zeros(()), jnp.zeros(()), metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        info, d = state.info, state.pipeline_state
        action = jnp.clip(action, -1.0, 1.0)
        rng, k_place, k_speed, k_push, k_twist = jax.random.split(info["rng"], 5)
        errors = info["errors"]
        pinch = d.site_xpos[self._pinch]

        # 1. The aim. After letting go the model's action is not used: the hand follows the rack as the
        # tracker sees it (the gripper is opening), as v3/place.py does.
        wanted, aim, speed, release = core.controller(
            jnp, action, info["push"], pinch, info["wanted"], info["speed"]
        )
        hist = info["history"]
        _, speed_seen_prev = core.tracker_estimate(jnp, hist, errors["delay"], errors["bias"], 0.0, 0.0)
        follow = jnp.concatenate([speed_seen_prev, jnp.zeros(1)])
        f_wanted = info["wanted"] + follow * core.CONTROL_DT
        f_wanted = pinch + jnp.clip(f_wanted - pinch, -core.WINDUP, core.WINDUP)
        released = info["released"]
        wanted = jnp.where(released, f_wanted, wanted)
        aim = jnp.where(released, f_wanted + core.LEAD * follow, aim)
        speed = jnp.where(released, follow, speed)
        released = released | release

        # 2. The rack's next decision's worth of motion, and 20 physics steps.
        motion = core.motion_step(jnp, info["motion_params"], info["motion"], info["h"])
        off0, off1 = info["motion"]["offset"], motion["offset"]
        ctrl = aim - jnp.array([0.0, 0.0, BASE])
        eq_active = d.eq_active.at[0].set(~released)

        def substep(carry, i):
            d, f, t = carry
            frac = (i + 1.0) / core.SUBSTEPS
            mocap = d.mocap_pos.at[0, :2].set(off0 + (off1 - off0) * frac)
            d = d.replace(mocap_pos=mocap, ctrl=ctrl, eq_active=eq_active)
            d = mjx.step(self.sys, d)
            return (d, f + d.sensordata[0:3], t + d.sensordata[3:6]), None

        (d, f_sum, t_sum), _ = jax.lax.scan(
            substep, (d, jnp.zeros(3), jnp.zeros(3)), jnp.arange(core.SUBSTEPS, dtype=jnp.float32)
        )
        f_mean, t_mean = f_sum / core.SUBSTEPS, t_sum / core.SUBSTEPS

        # 3. The wrist sensor, less the tare (what it reads with the hand still: everything under the sensor
        # hanging from it; after letting go, the tube no longer hangs from it).
        tare_f = info["tare_f"] - jnp.where(
            released & ~info["released"], jnp.array([0.0, 0.0, self._tube_weight()]), 0.0
        )
        tare_t = info["tare_t"]
        push_true = -(f_mean - tare_f)
        twist_true = -(t_mean - tare_t)
        push = push_true + errors["push_bias"] + errors["push_noise"] * jax.random.normal(k_push, (3,))
        twist = twist_true + errors["twist_bias"] + errors["twist_noise"] * jax.random.normal(k_twist, (3,))

        # 4. The tracker.
        hist = core.push_history(jnp, hist, off1)
        seen, speed_seen = core.tracker_estimate(
            jnp,
            hist,
            errors["delay"],
            errors["bias"],
            errors["place_noise"] * jax.random.normal(k_place, (2,)),
            errors["speed_noise"] * jax.random.normal(k_speed, (2,)),
        )

        # 5. Where everything really is, the points, and the end.
        new_pinch = d.site_xpos[self._pinch]
        tip = d.site_xpos[self._tip]
        h = tip[2] - REST_Z
        lateral = jnp.linalg.norm(tip[:2] - off1)
        tilt = jnp.arccos(jnp.clip(d.xmat[self._tube_body][2, 2], -1.0, 1.0))
        push_size = jnp.linalg.norm(push_true)
        gripped = ~info["released"]

        reward = jnp.where(gripped, W_PROGRESS * (info["h"] - h), 0.0)
        reward -= W_ALIGN * jnp.clip(lateral / 0.002, 0.0, 3.0) * (h > TOP_PLATE_H - 0.005) * gripped
        reward -= W_FORCE * jnp.maximum(push_size - 1.0, 0.0)
        reward -= W_TILT * tilt / 0.05
        reward -= W_TIME

        dropped = release & ~info["released"] & (info["h"] > RELEASE_MAX_H)
        over_force = push_size > core.FORCE_LIMIT
        slipped = gripped & (jnp.abs(push_true[2]) > info["grip_limit"])
        leaned = tilt > TILT_LIMIT
        went_off = (h > 0.13) | (lateral > 0.03)
        failed = dropped | over_force | slipped | leaned | went_off
        timer = jnp.where(released, info["release_timer"] + 1, 0)
        judged = released & (timer >= RELEASE_WAIT) & ~failed
        seated = judged & (h < SEATED_H) & (lateral < SEATED_OFF) & (tilt < SEATED_TILT)
        not_seated = judged & ~seated
        t = info["t"] + 1
        timeout = (t >= EPISODE) & ~failed & ~judged
        reward += jnp.where(seated, R_SEATED, 0.0) + jnp.where(not_seated, R_NOT_SEATED, 0.0)
        reward += jnp.where(failed, R_FAIL, 0.0) + jnp.where(timeout, R_TIMEOUT, 0.0)
        done = failed | judged | timeout

        hand_speed = (new_pinch - pinch) / core.CONTROL_DT
        new_info = {
            **info,
            "rng": rng,
            "motion": motion,
            "history": hist,
            "wanted": wanted,
            "last_action": action,
            "push": push,
            "speed": speed,
            "tare_f": tare_f,
            "tare_t": tare_t,
            "t": t,
            "released": released,
            "release_timer": timer,
            "h": h,
            "peak": jnp.maximum(info["peak"], push_size),
        }
        obs = self._observe(new_info, new_pinch, push, twist, hand_speed, seen, speed_seen, d)
        metrics = {
            **state.metrics,  # Brax's wrappers add their own (the reward)
            "seated": seated.astype(jnp.float32),
            "not_seated": not_seated.astype(jnp.float32),
            "dropped": dropped.astype(jnp.float32),
            "over_force": over_force.astype(jnp.float32),
            "slipped": slipped.astype(jnp.float32),
            "leaned": leaned.astype(jnp.float32),
            "went_off": went_off.astype(jnp.float32),
            "timeout": timeout.astype(jnp.float32),
            "peak_push": jnp.where(done, new_info["peak"], 0.0),
        }
        return state.replace(
            pipeline_state=d,
            obs=obs,
            reward=reward,
            done=done.astype(jnp.float32),
            metrics=metrics,
            info=new_info,
        )

    def _tube_weight(self):
        return self.sys.body_mass[self._tube_body] * scene_gravity()

    def _hanging_weight(self):
        """What the wrist sensor reads with the hand still: the weight of everything under it."""
        under = self.sys.body_mass[self._gripper] + self.sys.body_mass[self._carrier]
        return (under + self.sys.body_mass[self._tube_body]) * scene_gravity()

    # --- the model's input ---------------------------------------------------------------------------------

    def _observe(self, info, pinch, push, twist, hand_speed, seen, speed_seen, d) -> dict:
        state = core.observe(
            jnp, push, twist, pinch, hand_speed, info["wanted"], seen, speed_seen, info["last_action"]
        )
        tip = d.site_xpos[self._tip]
        offset = info["motion"]["offset"]
        tilt = d.qpos[self._tilt]
        extra = jnp.concatenate(
            [
                (offset - tip[:2]) / core.OFFSET_SCALE,
                info["motion"]["speed"] / core.SPEED_SCALE,
                ((tip[2] - REST_Z) / core.H_SCALE)[None],
                tilt / 0.05,
                (jnp.linalg.norm(push) / core.PUSH_SCALE)[None],
                (info["motion"]["phase"] / 3.0)[None],
                info["released"].astype(jnp.float32)[None],
                (info["t"] / EPISODE)[None],  # the time used: the critic can then foresee the 8 s timeout
            ]
        )
        return {"state": state, "privileged_state": jnp.concatenate([state, extra])}


def scene_gravity() -> float:
    return 9.81


def randomize(sys: mjx.Model, rng: jax.Array):
    """Different physics for each copy of the environment (Brax's domain randomisation)."""
    model = scene.build(BASE)
    rack = np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("rack")])
    tube_body = model.body("tube").id
    hand_dofs = np.array([model.joint(f"hand_{a}").dofadr[0] for a in "xyz"])
    tilt_joints = np.array([model.joint(f"grip_tilt_{a}").id for a in "xy"])

    @jax.vmap
    def one(key):
        k = jax.random.split(key, 6)
        friction = sys.geom_friction.at[rack, 0].set(jax.random.uniform(k[0], minval=0.3, maxval=0.9))
        mass_scale = jax.random.uniform(k[1], minval=0.5, maxval=2.0)  # 15 to 60 g
        body_mass = sys.body_mass.at[tube_body].multiply(mass_scale)
        body_inertia = sys.body_inertia.at[tube_body].multiply(mass_scale)
        kp = scene.HAND_KP * jax.random.uniform(k[2], minval=0.75, maxval=1.5)
        lag = jax.random.uniform(k[3], minval=0.15, maxval=0.25)
        gain = sys.actuator_gainprm.at[:, 0].set(kp)
        bias = sys.actuator_biasprm.at[:, 1].set(-kp).at[:, 2].set(-kp * lag)
        armature = sys.dof_armature.at[hand_dofs].set(
            scene.HAND_MASS * jax.random.uniform(k[4], minval=0.75, maxval=1.5)
        )
        stiffness = sys.jnt_stiffness.at[tilt_joints].set(
            scene.GRIP_TILT * jax.random.uniform(k[5], minval=0.5, maxval=2.0)
        )
        return friction, body_mass, body_inertia, gain, bias, armature, stiffness

    friction, body_mass, body_inertia, gain, bias, armature, stiffness = one(rng)
    sys_v = sys.tree_replace(
        {
            "geom_friction": friction,
            "body_mass": body_mass,
            "body_inertia": body_inertia,
            "actuator_gainprm": gain,
            "actuator_biasprm": bias,
            "dof_armature": armature,
            "jnt_stiffness": stiffness,
        }
    )
    in_axes = jax.tree_util.tree_map(lambda x: None, sys)
    in_axes = in_axes.tree_replace(
        {
            "geom_friction": 0,
            "body_mass": 0,
            "body_inertia": 0,
            "actuator_gainprm": 0,
            "actuator_biasprm": 0,
            "dof_armature": 0,
            "jnt_stiffness": 0,
        }
    )
    return sys_v, in_axes
