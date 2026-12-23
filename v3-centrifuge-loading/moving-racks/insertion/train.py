"""Train the insertion model by trial and error (Brax PPO on MJX), in stages, saving as it goes.

    python -m insertion.train --name first                  # on Kaggle's GPU (kaggle/README.md)
    python -m insertion.train --name smoke --smoke          # a few seconds on a CPU: checks it all runs

**One model, two parts.** The *policy* (the model used on the robot) sees only the 22 numbers a real robot
has (core.observe). The *critic*, used only during training to judge how good a moment is, also sees the
truth (where the rack really is, its real speed, the tube's lean: env._observe). This is "asymmetric
actor-critic": the truth speeds up learning, and nothing of it is needed afterwards.

**Stages** (core.motion_ranges): 1, the rack slow and smooth; 2, everything. Each stage starts from the last
one's model.

**Discount.** A point earned 1 s (50 decisions) later is worth 0.995^50 = 0.78 now. A good insertion takes
3 to 6 s, so the +20 for a seated tube still counts from the first decision (at 0.99, the first value, it
had shrunk to a twentieth).

**Stopping by itself.** After each save it looks at the latest score: if the tries have become very short
(the model ends them on purpose, as the first run did) or almost nothing is seated at the end of stage 1,
it stops ("NOT LEARNING" in the log) instead of using the session's GPU hours for nothing.

**Saving and going on.** Kaggle stops a session after 12 hours. Every few million steps the model is saved
(``runs/<name>/stage<k>/from<step>/``) and exported for v3 (``runs/<name>/policy.npz``), and
``runs/<name>/progress.json`` says how far each stage got. Run the same command again (in a new session) and
it goes on from the last save.
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
from brax.envs.wrappers import training as wrappers
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo

from . import VERSION
from .env import EPISODE, Insertion, randomize
from .policy import export

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

STAGES = (
    {"level": 1.0, "steps": 30_000_000},
    {"level": 2.0, "steps": 120_000_000},
)
POLICY_LAYERS = (128, 128, 128)
CRITIC_LAYERS = (256, 256, 256, 256)
DISCOUNT = 0.995
# The checks after each save (on the latest score, 256 tries): stop if the tries average fewer decisions than
# SHORTEST (the first run: 1.0), or if under SEATED_AFTER_STAGE1 of them are seated when stage 1 ends (a
# model that just rams straight down seats 55 % at stage 1's level; the programmed baseline 100 %).
SHORTEST = 20
SEATED_AFTER_STAGE1 = 0.05


class FreshAutoReset(wrappers.Wrapper):
    """Brax's own auto-reset starts every new try from the same first state. This one draws a new try
    (new rack motion, errors, start) each time, from the environment's own random key."""

    KEYS = None

    def reset(self, rng):
        state = self.env.reset(rng)
        if FreshAutoReset.KEYS is None:
            FreshAutoReset.KEYS = tuple(
                k for k in state.info if k not in ("steps", "truncation", "episode_done", "episode_metrics")
            )
        return state

    def step(self, state, action):
        steps = jnp.where(state.done, jnp.zeros_like(state.info["steps"]), state.info["steps"])
        state.info.update(steps=steps)
        state = state.replace(done=jnp.zeros_like(state.done))
        state = self.env.step(state, action)
        keys = jax.vmap(lambda k: jax.random.split(k)[0])(state.info["rng"])
        fresh = self.env.reset(keys)

        def pick(new, old):
            done = state.done.reshape((-1,) + (1,) * (old.ndim - 1))
            return jnp.where(done > 0.5, new, old)

        info = dict(state.info)
        for k in FreshAutoReset.KEYS:
            info[k] = jax.tree_util.tree_map(pick, fresh.info[k], state.info[k])
        return state.replace(
            pipeline_state=jax.tree_util.tree_map(pick, fresh.pipeline_state, state.pipeline_state),
            obs=jax.tree_util.tree_map(pick, fresh.obs, state.obs),
            info=info,
        )


def wrap(env, episode_length, action_repeat, randomization_fn=None):
    if randomization_fn is None:
        env = wrappers.VmapWrapper(env)
    else:
        env = wrappers.DomainRandomizationVmapWrapper(env, randomization_fn)
    env = wrappers.EpisodeWrapper(env, episode_length, action_repeat)
    return FreshAutoReset(env)


def settings(smoke: bool) -> dict:
    if smoke:
        return dict(
            num_envs=8, batch_size=8, num_minibatches=2, unroll_length=10, num_evals=1, num_eval_envs=8
        )
    # num_evals=1: one score per save, at its end (2 would score at the start too: the last save's again)
    return dict(
        num_envs=2048, batch_size=512, num_minibatches=32, unroll_length=20, num_evals=1, num_eval_envs=256
    )


class OutOfTime(Exception):
    """The session's time is nearly up: stop after the last save (run again to go on)."""


class NotLearning(Exception):
    """The latest score shows the model is not learning the task: stop (see SHORTEST, SEATED_AFTER_STAGE1)."""


def check_learning(k: int, done: int, steps: int, score: dict) -> None:
    """Raise NotLearning if the latest score (the eval/ numbers of the last save) is hopeless."""
    length = score.get("eval/avg_episode_length")
    seated = score.get("eval/episode_seated")
    if length is not None and length < SHORTEST:
        raise NotLearning(f"the tries end after {length:.1f} decisions on average (under {SHORTEST})")
    # (A short trial run, --scale 0.02, is too short to judge.)
    if k == 1 and done >= steps >= 10_000_000 and seated is not None and seated < SEATED_AFTER_STAGE1:
        raise NotLearning(
            f"stage 1 ended with {seated:.0%} of the tries seated (under {SEATED_AFTER_STAGE1:.0%})"
        )


def train_stage(
    name: str,
    k: int,
    stage: dict,
    steps: int,
    restore: str | None,
    smoke: bool,
    chunk: int,
    deadline: float | None = None,
) -> str:
    """Train ``steps`` more steps of stage ``k`` in chunks of ``chunk``, saving after each. Returns the last
    checkpoint's path. With ``deadline`` (a time.time()), a chunk starts only if it should end before it
    (judged by the longest chunk so far); otherwise OutOfTime."""
    run = RUNS / name
    env = Insertion(stage["level"])
    network = functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=POLICY_LAYERS,
        value_hidden_layer_sizes=CRITIC_LAYERS,
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )
    progress_file = run / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
    log = run / "log.jsonl"
    done = progress.get(f"stage{k}", 0)
    longest = 0.0
    score: dict = {}
    while done < steps:
        n = min(chunk, steps - done)
        t0 = time.time()
        if deadline is not None and t0 + 1.1 * longest * n / chunk > deadline:
            raise OutOfTime

        def on_progress(step, metrics, n_done=done, t0=t0):
            line = {"stage": k, "step": n_done + int(step), "seconds": round(time.time() - t0)}
            line.update(
                {m: round(float(v), 4) for m, v in metrics.items() if "episode" in m or m.startswith("eval/")}
            )
            score.clear()
            score.update(line)
            with log.open("a") as f:
                f.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)

        ckpt_dir = (
            run / f"stage{k}" / f"from{done:012d}"
        )  # each chunk its own folder (Brax counts from 0 again)
        make_policy, params, _ = ppo.train(
            environment=env,
            num_timesteps=n,
            episode_length=EPISODE + 10,
            wrap_env_fn=wrap,
            randomization_fn=randomize,
            network_factory=network,
            normalize_observations=True,
            learning_rate=3e-4,
            entropy_cost=1e-2,
            discounting=DISCOUNT,
            gae_lambda=0.95,
            num_updates_per_batch=4,
            reward_scaling=1.0,
            clipping_epsilon=0.2,
            max_grad_norm=1.0,
            seed=k * 1000 + done // max(chunk, 1),
            progress_fn=on_progress,
            save_checkpoint_path=str(ckpt_dir),
            restore_checkpoint_path=restore,
            **settings(smoke),
        )
        done += n
        longest = max(longest, (time.time() - t0) * chunk / n)
        restore = latest_checkpoint(ckpt_dir)
        export(params, run / "policy.npz", meta={"stage": k, "level": stage["level"], "steps_in_stage": done})
        progress[f"stage{k}"] = done
        # Relative to the run's folder: a new Kaggle session may put the folder somewhere else.
        progress["latest"] = str(Path(restore).relative_to(run)) if restore else None
        progress_file.write_text(json.dumps(progress, indent=1))
        print(f"stage {k}: {done:,} of {steps:,} steps; saved {restore} and policy.npz", flush=True)
        if not smoke:
            check_learning(k, done, steps, score)
    return restore


def latest_checkpoint(folder: Path) -> str | None:
    found = sorted(
        (p for p in folder.glob("*") if p.is_dir()), key=lambda p: int(p.name) if p.name.isdigit() else -1
    )
    return str(found[-1]) if found else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="first")
    p.add_argument("--smoke", action="store_true", help="a tiny run on the CPU, to check everything works")
    p.add_argument("--chunk", type=int, default=10_000_000, help="steps between saves")
    p.add_argument(
        "--scale", type=float, default=1.0, help="multiply every stage's steps (0.1: a short trial)"
    )
    p.add_argument(
        "--hours",
        type=float,
        default=None,
        help="stop cleanly (after a save) before this many hours: Kaggle stops a session at 12",
    )
    a = p.parse_args()
    deadline = time.time() + a.hours * 3600 if a.hours else None
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    print(f"insertion code version {VERSION}; devices:", jax.devices(), flush=True)
    stages = [{**s, "steps": int(s["steps"] * a.scale)} for s in STAGES]
    if a.smoke:
        stages = [{**s, "steps": 2_000} for s in STAGES]
        a.chunk = 1_000
    progress_file = run / "progress.json"
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
    restore = str(run / progress["latest"]) if progress.get("latest") else None
    for k, stage in enumerate(stages, start=1):
        if progress.get(f"stage{k}", 0) >= stage["steps"]:
            continue
        try:
            restore = train_stage(a.name, k, stage, stage["steps"], restore, a.smoke, a.chunk, deadline)
        except OutOfTime:
            print(f"out of time for this session, stopped after the last save: {progress_file.read_text()}")
            print("NOT FINISHED: run again (attach this version's output) to go on", flush=True)
            return
        except NotLearning as e:
            progress = json.loads(progress_file.read_text())
            progress["stopped"] = str(e)
            progress_file.write_text(json.dumps(progress, indent=1))
            print(f"NOT LEARNING, stopped: {e}. Send the log (runs/{a.name}/log.jsonl).", flush=True)
            return
        progress = json.loads(progress_file.read_text())
    progress["finished"] = True
    progress_file.write_text(json.dumps(progress, indent=1))
    print("finished:", json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
