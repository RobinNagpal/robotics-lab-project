"""Score an insertion policy (the programmed baseline, or a trained model) on many tries at once.

Each try runs until it ends once (seated, not seated, a failure, or 8 s), with its own rack motion, errors
and physics, as in training. The result says how each try ended, and the success rate per part of the test
grid (when the rack started moving, smooth or jerky, how fast), so the parts that fail can be seen.

    python -m insertion.evaluate --policy baseline --tries 256 --level 2
    python -m insertion.evaluate --policy runs/first/policy.npz --tries 4096
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import baseline, core
from .env import EPISODE, METRICS, Insertion, randomize

BANDS = ("moving at the start", "above the rack", "tip at the top plate", "inside", "at the bottom")


def policy_fn(name: str):
    """``baseline``, or the path of an exported model (policy.npz): a function obs -> action, in jax."""
    if name == "baseline":
        return lambda obs: baseline.act(jnp, obs)
    from .policy import Policy

    p = Policy.load(name)
    return lambda obs: p.act(jnp, obs)


def run(name: str, tries: int, level: float, seed: int = 0) -> list[dict]:
    env = Insertion(level)
    act = policy_fn(name)
    keys = jax.random.split(jax.random.PRNGKey(seed), tries + 1)
    sys_v, in_axes = randomize(env.sys, jax.random.split(keys[0], tries))

    def with_sys(sys, fn, *args):
        old = env.sys
        env.sys = sys
        try:
            return fn(*args)
        finally:
            env.sys = old

    reset = jax.jit(jax.vmap(lambda s, k: with_sys(s, env.reset, k), in_axes=(in_axes, 0)))
    step = jax.jit(jax.vmap(lambda s, st, a: with_sys(s, env.step, st, a), in_axes=(in_axes, 0, 0)))
    state = reset(sys_v, keys[1:])
    params = jax.tree_util.tree_map(np.asarray, state.info["motion_params"])
    ended = np.zeros(tries, bool)
    outcome = np.full(tries, "", dtype=object)
    peak = np.zeros(tries)
    seconds_used = np.zeros(tries)
    t0 = time.time()
    for _ in range(EPISODE + 1):
        state = step(sys_v, state, act(state.obs["state"]))
        done = np.asarray(state.done) > 0.5
        new = done & ~ended
        if new.any():
            for m in METRICS[:-1]:
                hit = new & (np.asarray(state.metrics[m]) > 0.5)
                outcome[hit] = m
            peak[new] = np.asarray(state.info["peak"])[new]
            seconds_used[new] = np.asarray(state.info["t"])[new] * core.CONTROL_DT
            ended |= new
        if ended.all():
            break
    seconds = time.time() - t0
    out = []
    for i in range(tries):
        trig = float(params["trigger_h"][i])
        moves = int(params["moves"][i])
        band = "never moves" if moves == 0 or trig < -0.5 else BANDS[_band(trig)]
        out.append(
            {
                "outcome": outcome[i] or "timeout",
                "when": band,
                "jerky": bool(params["jerky"][i] > 0.5) and moves > 0,
                "fastest_cm_s": round(float(params["speeds"][i][: max(moves, 1)].max()) * 100, 1)
                if moves
                else 0.0,
                "peak_push_N": round(float(peak[i]), 2),
                "seconds": round(float(seconds_used[i]), 2),
            }
        )
    print(f"{tries} tries in {seconds:.0f} s")
    return out


def _band(trigger_h: float) -> int:
    for i, (lo, hi, _) in enumerate(core.TRIGGER_BANDS):
        if lo <= trigger_h <= hi:
            return i
    return 3


def summary(rows: list[dict]) -> dict:
    def rate(rs):
        return {
            "tries": len(rs),
            "seated": round(sum(r["outcome"] == "seated" for r in rs) / max(len(rs), 1), 3),
        }

    outcomes = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    grid = {}
    for when in ("never moves", *BANDS):
        for jerky in (False, True):
            rs = [r for r in rows if r["when"] == when and r["jerky"] == jerky]
            if rs:
                grid[f"{when}, {'jerky' if jerky else 'smooth'}"] = rate(rs)
    fast = [r for r in rows if r["fastest_cm_s"] >= 2.0]
    return {
        "seated": rate(rows),
        "outcomes": outcomes,
        "grid": grid,
        "fast (2 cm/s or more)": rate(fast),
        "peak push, median N": float(np.median([r["peak_push_N"] for r in rows])),
        "seconds to seat, median": float(
            np.median([r["seconds"] for r in rows if r["outcome"] == "seated"] or [0])
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="baseline")
    p.add_argument("--tries", type=int, default=256)
    p.add_argument("--level", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="")
    a = p.parse_args()
    rows = run(a.policy, a.tries, a.level, a.seed)
    s = summary(rows)
    print(json.dumps(s, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(
            json.dumps({"policy": a.policy, "level": a.level, "summary": s, "tries": rows}, indent=1)
        )


if __name__ == "__main__":
    main()
