"""Many put backs from the same moments, in v3's scene: a quicker and larger test than whole Step 1 runs.

Step 1 runs as usual (the baseline puts the tubes back). Just before every put back the process is copied
(fork), once for each player and each new rack motion, and every copy does only that put back and is judged.
So all players start from exactly the same moment, with the same rack motions and tracker errors.

    make v3-put-backs                                    # see the Makefile
    python -m v3.put_backs --seeds 0 2 3 --motions 4 --players baseline runs/full2/policy.npz

A player may end in ``@2.5``: "let go" then works only within 2.5 mm of the seat (else core.RELEASE_GATE).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from insertion import core

from . import step1
from .place import Placer

NEW_MOTION = 100_000  # seeds of the new rack motions start here: none is used by step1


def one(placer: Placer, args, truth, player: str, motion: int, seed: int) -> dict:
    """In a copy: this put back by ``player``, the rack moving by script ``motion``."""
    cell, tube, _ = args
    arm, mover, tracker = placer.arm, placer.mover, placer.tracker
    name, _, gate = player.partition("@")
    placer.policy = step1.load_policy(name)
    if gate:
        core.RELEASE_GATE = float(gate) / 1000
    rng = np.random.default_rng([NEW_MOTION, seed, cell, motion])
    mover.rng = np.random.default_rng(rng.integers(2**32))
    tracker.rng = np.random.default_rng(rng.integers(2**32))
    tracker.errors = core.sample_errors_np(rng)
    lean = math.degrees(math.acos(min(1.0, arm.data.xmat[tube].reshape(3, 3)[2, 2])))
    placing = PUT_BACK(placer, *args)
    mover.freeze()
    arm.wait(1.0)
    seen = step1.examine(arm.model, arm.data, truth, mover)
    script = next((m for m in mover.log[::-1] if m["why"] == "while placing"), None)
    return {
        "seed": seed,
        "cell": cell,
        "motion": motion,
        "player": player,
        "let_go": placing.ok,
        "why": placing.why,
        "seconds": placing.seconds,
        "peak_push_n": placing.peak_push_n,
        "released_h_mm": placing.released_h_mm,
        "lean_in_fingers_deg": round(lean, 2),
        "rack_moved_mm": placing.rack_moved_mm,
        "script": script,
        **seen[arm.model.body(tube).name],
    }


PUT_BACK = Placer.put_back


def run_seed(job) -> list[dict]:
    seed, players, motions, copies = job
    rows, truths = [], []
    folder = Path(tempfile.mkdtemp())
    build = step1_build(truths)

    def put_back(placer, *args):
        jobs = [(p, m) for m in range(motions) for p in players]
        running, files = 0, []
        for i, (player, motion) in enumerate(jobs):
            if running >= copies:
                os.wait()
                running -= 1
            files.append(folder / f"{args[0]}-{i}.json")
            if os.fork() == 0:
                try:
                    files[-1].write_text(json.dumps(one(placer, args, truths[0], player, motion, seed)))
                finally:
                    os._exit(0)
            running += 1
        for _ in range(running):
            os.wait()
        for f, (player, motion) in zip(files, jobs, strict=True):
            if f.exists():
                rows.append(json.loads(f.read_text()))
            else:
                print(f"seed {seed} cell {args[0]}: no result for {player}, motion {motion}", flush=True)
        done = len({r["cell"] for r in rows})
        print(f"seed {seed}: put back {done} done, {len(rows)} tries", flush=True)
        return PUT_BACK(placer, *args)

    Placer.put_back = put_back
    with build:
        step1.run_seed((seed, "baseline"))
    return rows


class step1_build:
    """Keeps the truth (which tube is in which cell) step1.run_seed builds, for the examiner."""

    def __init__(self, truths: list):
        import test_scenes

        self.scenes, self.original, self.truths = test_scenes, test_scenes.build, truths

    def __enter__(self):
        def build(*a, **k):
            out = self.original(*a, **k)
            self.truths.append(out[2])
            return out

        self.scenes.build = build

    def __exit__(self, *_):
        self.scenes.build = self.original


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--players", nargs="+", default=["baseline", "runs/full2/policy.npz"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 2, 3])
    p.add_argument("--motions", type=int, default=4, help="new rack motions for each put back")
    p.add_argument("--workers", type=int, default=2, help="seeds at once")
    p.add_argument("--copies", type=int, default=2, help="copies at once per seed (workers x copies cores)")
    p.add_argument("--name", default="put_backs")
    a = p.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [(s, a.players, a.motions, a.copies) for s in a.seeds]
        rows = [r for part in pool.map(run_seed, jobs) for r in part]
    step1.OUT.mkdir(parents=True, exist_ok=True)
    (step1.OUT / f"{a.name}.json").write_text(json.dumps(rows, indent=1))
    print(f"{time.time() - t0:.0f} s")
    for player in a.players:
        rs = [r for r in rows if r["player"] == player]
        push = np.array([r["peak_push_n"] for r in rs] or [0.0])
        print(
            f"{player}: seated {sum(r['seated'] for r in rs)} of {len(rs)}; "
            f"stopped {sum(not r['let_go'] for r in rs)}; push median {np.median(push):.1f} N, "
            f"most {push.max():.1f} N; {np.median([r['seconds'] for r in rs] or [0]):.1f} s"
        )


if __name__ == "__main__":
    main()
