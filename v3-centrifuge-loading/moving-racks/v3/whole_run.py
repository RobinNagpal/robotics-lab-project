"""v3's whole job (Step 6) with the sample rack moving during Step 1, the put backs by the insertion model.

    cd v3-centrifuge-loading/moving-racks
    make v3-whole POLICY=baseline SEEDS="0 1 2 3"
    make v3-whole POLICY=runs/first/policy.npz

How it fits into Step 6 (step-6-whole-run/run.py, ``run_seed``'s optional ``moving``):

- the scene is built with the sample rack as a moving rack;
- Step 1 weighs the samples with v3/step1.MovingWeigher: each picked from, and put back into, the moving
  rack; the last few centimetres of each put back are the insertion model's;
- after Step 1 the rack comes to rest (the rack's script finishes its move and no new one starts), and the
  bench layout's record of where the rack stands is set to where the tracker sees it, so Steps 2 to 5 (and
  Step 4's picks from that rack) work as before, from there;
- the examiner is Step 6's own (loaded, balanced, nothing spilled), plus every tube of the rack standing in
  its cell after Step 1.

Step 0 runs before the rack ever moves. ``--step0 known`` (the default) hands Steps 1 to 5 Step 0's known
answer for each seed (SAM 3 was right on all 20 seeds: step-6-whole-run/docs/results.md) instead of running
SAM 3 again (3.4 GB, minutes per seed on this Mac); ``--step0 sam`` runs it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs" / "v3"


class MovingRack:
    """What Step 6's run_seed needs for a moving rack: the hooks, the Step 1 weigher, and after Step 1."""

    def __init__(self, arm, truth, seed: int, policy: str, rack: str):
        from .place import ForceMeter, Placer
        from .rack import Hooks, RackMover, RackTracker
        from .step1 import load_policy

        self.arm, self.truth, self.rack = arm, truth, rack
        self.mover = RackMover(arm.model, arm.data, rack, seed)
        self.tracker = RackTracker(self.mover, seed)
        self.meter = ForceMeter(arm.model, arm.data)
        arm.on_step = Hooks(self.mover, self.tracker, self.meter)
        self.placer = Placer(arm, self.mover, self.tracker, self.meter, load_policy(policy), rack)
        self._weigher = None
        self._layout_before = None
        self.after_step1_tubes: dict = {}

    def weigher(self):
        from .step1 import MovingWeigher

        self._weigher = MovingWeigher(self.arm, self.placer)
        return self._weigher

    def after_step1(self) -> None:
        """Let the rack finish its move and stay still; then record where the tracker sees it."""
        from centrifuge_scene import settings

        from .step1 import examine

        self.mover.freeze()
        for _ in range(200):  # at most 10 s for a running move to end
            if not self.mover.moving:
                break
            self.arm.wait(0.05)
        self.arm.wait(0.5)
        self.after_step1_tubes = examine(self.arm.model, self.arm.data, self.truth, self.mover)
        seen = np.mean([self.tracker.rack_xy()[0] for _ in range(10)], axis=0)  # a short look, averaged
        self._layout_before = getattr(settings.LAYOUT, self.rack)
        # The layout is the robot's record of where things stand; every step reads this one object.
        object.__setattr__(settings.LAYOUT, self.rack, (float(seen[0]), float(seen[1])))

    def restore_layout(self) -> None:
        from centrifuge_scene import settings

        if self._layout_before is not None:
            object.__setattr__(settings.LAYOUT, self.rack, self._layout_before)
            self._layout_before = None

    def report(self) -> dict:
        in_rack = [n for n, (r, _) in self.truth.cells.items() if r == self.rack]
        placings = self._weigher.placings if self._weigher else []
        return {
            "rack": self.rack,
            "rack_moved_to_mm": np.round(self.mover.offset * 1000, 1).tolist(),
            "rack_moves": len(self.mover.log),
            "moves_while_placing": sum(m["why"] == "while placing" for m in self.mover.log),
            "put_backs": [{k: v for k, v in p.__dict__.items() if k != "steps"} for p in placings],
            "seated_after_step1": sum(
                self.after_step1_tubes.get(n, {}).get("seated", False) for n in in_rack
            ),
            "tubes_in_rack": len(in_rack),
        }


def known_step0(seeds) -> dict:
    """Step 0's answer for each seed, as SAM 3 gave it on the whole run (right on all 20): built from the
    scene's record, in Step 0's own format."""
    import test_scenes
    from centrifuge_scene.settings import SAMPLE_COLOURS

    names = ("red", "yellow", "green", "purple", "orange")
    out = {}
    for seed in seeds:
        _, _, truth = test_scenes.build(seed, changed=False)
        cells = {}
        for name, (rack, cell) in truth.cells.items():
            if name in truth.samples:
                kind, colour = "sample", names[SAMPLE_COLOURS.index(truth.samples[name].colour)]
            elif name.startswith("water"):
                kind, colour = "water", "blue"
            else:
                kind, colour = "empty", "none"
            cells[f"{rack}/{cell}"] = {"kind": kind, "colour": colour}
        out[seed] = {"cells": cells, "seconds": 0.0, "right": True}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="baseline")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--workers", type=int, default=1, help="at most 4 on this Mac")
    p.add_argument("--rack", default="sample_rack")
    p.add_argument("--step0", choices=["known", "sam"], default="known")
    p.add_argument("--name", default="")
    a = p.parse_args()
    sys.path.insert(0, str(HERE.parents[1] / "step-6-whole-run"))
    import run as step6

    step0 = known_step0(a.seeds) if a.step0 == "known" else step6.find_tubes(a.seeds)
    moving = {"rack": a.rack, "policy": a.policy}
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(step6.run_seed, [(s, step0[s], moving) for s in a.seeds]):
            rows.append(r)
            m = r.get("moving", {})
            print(
                f"{'ok ' if r['success'] else 'BAD'} seed {r['seed']:2d} {r['scenario']:8s} {r['report']} | "
                f"rack: {m.get('seated_after_step1')} of {m.get('tubes_in_rack')} seated after Step 1, "
                f"{m.get('moves_while_placing')} moves while placing | spilled {r['balls_spilled']} "
                f"{r['wall_seconds']:.0f} s {r['error']}",
                flush=True,
            )
    OUT.mkdir(parents=True, exist_ok=True)
    name = a.name or ("baseline" if a.policy == "baseline" else Path(a.policy).parent.name)
    (OUT / f"whole_{name}.json").write_text(json.dumps(rows, indent=1, default=str))
    ok, took = sum(r["success"] for r in rows), time.time() - t0
    print(f"\nwhole job right (loaded, balanced, nothing spilled): {ok} of {len(rows)} in {took:.0f} s")


if __name__ == "__main__":
    main()
