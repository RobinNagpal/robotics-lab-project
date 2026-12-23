"""How fast the training scene runs here, and so how long training would take (a minute or two).

python -m insertion.speed                      # tries 256, 1024 and 2048 copies at once
python -m insertion.speed --envs 4096
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp

from . import baseline, core
from .env import Insertion, randomize
from .train import STAGES


def measure(n: int, steps: int = 40) -> float:
    """Decisions per second with ``n`` copies of the environment stepping together."""
    env = Insertion(2.0)
    keys = jax.random.split(jax.random.PRNGKey(0), n + 1)
    sys_v, in_axes = randomize(env.sys, jax.random.split(keys[0], n))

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
    state = step(sys_v, state, baseline.act(jnp, state.obs["state"]))  # compile
    jax.block_until_ready(state.reward)
    t = time.time()
    for _ in range(steps):
        state = step(sys_v, state, baseline.act(jnp, state.obs["state"]))
    jax.block_until_ready(state.reward)
    return n * steps / (time.time() - t)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, nargs="+", default=[256, 1024, 2048])
    a = p.parse_args()
    print("devices:", jax.devices(), flush=True)
    total = sum(s["steps"] for s in STAGES)
    for n in a.envs:
        rate = measure(n)
        print(
            f"{n:5d} at once: {rate:9,.0f} decisions/s ({rate * core.SUBSTEPS:11,.0f} physics steps/s); "
            f"the full training ({total / 1e6:.0f} M decisions, both stages) would take about "
            f"{total / rate / 3600 * 1.3:.1f} h (stepping only, plus about 30 % for learning)",
            flush=True,
        )


if __name__ == "__main__":
    main()
