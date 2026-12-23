"""Play tries with simple behaviours and split every decision's points by rule (for the reward document).

The points themselves are env.step's. Here each rule's share is worked out again with the same formulas; the
push's share is what is left over, and it must fit the pushes the try really had (checked: it stops if not).
So the pictures in docs/moving-racks/reward-system.md show the real points (drawn by
insertion/reward_pictures.py).

    python -m insertion.reward_tries --tries 64          # on the CPU; saves runs/reward/*.npz
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import baseline, core
from . import env as E
from .geometry import REST_Z, TOP_PLATE_H
from .train import RUNS

RULES = ("down", "off_centre", "push", "lean", "time", "end")


def good(obs, key):
    """The programmed baseline: line up, go down gently, let go at the bottom."""
    return baseline.act(jnp, obs)


def straight_down(obs, key):
    """Full speed down, never lining up; let go as soon as the fingers allow it."""
    a = jnp.zeros((*obs.shape[:-1], core.ACTION_SIZE))
    return a.at[..., 2].set(-1.0).at[..., 3].set(-1.0).at[..., 4].set(1.0)


def hover(obs, key):
    """Follow the cell, never go down."""
    return baseline.act(jnp, obs).at[..., 2].set(0.0).at[..., 4].set(-1.0)


def random_moves(obs, key):
    """What a new, untrained model does."""
    return jax.random.uniform(key, (*obs.shape[:-1], core.ACTION_SIZE), minval=-1.0, maxval=1.0)


BEHAVIOURS = {"good": good, "straight_down": straight_down, "hover": hover, "random": random_moves}


def split(env, before, after) -> dict:
    """One decision's points by rule: the formulas of env.step (its part 5)."""
    i0, i1, d = before.info, after.info, after.pipeline_state
    tip = d.site_xpos[env._tip]
    h = tip[2] - REST_Z
    lateral = jnp.linalg.norm(tip[:2] - i1["motion"]["offset"])
    tilt = jnp.arccos(jnp.clip(d.xmat[env._tube_body][2, 2], -1.0, 1.0))
    gripped = ~i0["released"]
    m = after.metrics
    failed = m["dropped"] + m["over_force"] + m["slipped"] + m["leaned"] + m["went_off"] > 0.5
    parts = {
        "down": jnp.where(gripped, E.W_PROGRESS * (i0["h"] - h), 0.0),
        "off_centre": -E.W_ALIGN * jnp.clip(lateral / 0.002, 0.0, 3.0) * (h > TOP_PLATE_H - 0.005) * gripped,
        "lean": -E.W_TILT * tilt / 0.05,
        "time": jnp.asarray(-E.W_TIME),
        "end": m["seated"] * E.R_SEATED
        + m["not_seated"] * E.R_NOT_SEATED
        + failed * E.R_FAIL
        + m["timeout"] * E.R_TIMEOUT,
    }
    # env.step does not keep the true push (only the noisy one): its share is the rest (play checks it)
    parts["push"] = after.reward - sum(parts.values())
    return {**parts, "h": h, "lateral": lateral, "tilt": tilt}


def play(env, act, tries: int, seed: int) -> dict:
    keys = jax.random.split(jax.random.PRNGKey(seed), tries + 1)
    sys_v, axes = E.randomize(env.sys, jax.random.split(keys[0], tries))

    def with_sys(sys, fn, *args):
        old, env.sys = env.sys, sys
        try:
            return fn(*args)
        finally:
            env.sys = old

    def one(sys, state, action):
        after = with_sys(sys, env.step, state, action)
        return after, split(env, state, after)

    reset = jax.jit(jax.vmap(lambda s, k: with_sys(s, env.reset, k), in_axes=(axes, 0)))
    step = jax.jit(jax.vmap(one, in_axes=(axes, 0, 0)))
    state = reset(sys_v, keys[1:])
    rows, alive = [], np.ones(tries, bool)
    for t in range(E.EPISODE):
        action = act(state.obs["state"], jax.random.PRNGKey(seed * 10_000 + t))
        state, parts = step(sys_v, state, action)
        row = {k: np.asarray(v) for k, v in parts.items()}
        row["reward"] = np.asarray(state.reward)
        row["qpos"] = np.asarray(state.pipeline_state.qpos)
        row["rack"] = np.asarray(state.info["motion"]["offset"])
        row["peak"] = np.asarray(state.info["peak"])
        row["released"] = np.asarray(state.info["released"])
        row["alive"] = alive.copy()
        done = np.asarray(state.done) > 0.5
        row["outcome"] = np.stack([np.asarray(state.metrics[m]) for m in E.METRICS[:-1]], -1)
        rows.append(row)
        alive &= ~done
        if not alive.any():
            break
    out = {k: np.stack([r[k] for r in rows], 1) for k in rows[0]}
    out["trigger_h"] = np.asarray(state.info["motion_params"]["trigger_h"])
    # The push's share is a remainder: it must be a penalty for a push the try really had, or zero.
    share, peak = out["push"][out["alive"]], out["peak"][out["alive"]]
    limit = -E.W_FORCE * np.maximum(peak - 1.0, 0.0)
    assert (share < 2e-4).all() and (share > limit - 2e-4).all(), "the shares do not match env.step's points"
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tries", type=int, default=64)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--level", type=float, default=2.0)
    p.add_argument(
        "--only", nargs="*", default=list(BEHAVIOURS), help="run these (one process each is faster)"
    )
    a = p.parse_args()
    env = E.Insertion(a.level)
    folder = RUNS / "reward"
    folder.mkdir(parents=True, exist_ok=True)
    for name in a.only:
        act = BEHAVIOURS[name]
        t0 = time.time()
        out = play(env, act, a.tries, a.seed)
        np.savez_compressed(folder / f"{name}.npz", **out)
        alive = out["alive"]
        ends = (out["outcome"] * alive[..., None]).sum((0, 1)).astype(int)
        shares = {r: round(float((out[r] * alive).sum(1).mean()), 2) for r in RULES}
        total = round(float((out["reward"] * alive).sum(1).mean()), 2)
        print(name, f"{time.time() - t0:.0f} s", dict(zip(E.METRICS[:-1], ends.tolist(), strict=True)))
        print("  points per try:", total, shares, "decisions:", round(float(alive.sum(1).mean())), flush=True)


if __name__ == "__main__":
    main()
