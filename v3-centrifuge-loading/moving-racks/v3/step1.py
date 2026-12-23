"""v3's Step 1 with the sample rack moving: weigh every sample, picking it from and putting it back into the
moving rack, the last few centimetres by the insertion model (or the programmed baseline).

    cd v3-centrifuge-loading/moving-racks
    make v3-step1 POLICY=baseline SEEDS="0 1 2"          # see the Makefile
    make v3-step1 POLICY=runs/first/policy.npz

What is judged, for every sample (the examiner reads the simulator; the arm never does): standing in its own
cell of the rack where the rack is now (tip within 3 mm of the cell's centre and of resting, leaning under
3 degrees), nothing else moved, no ball spilled.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from centrifuge_scene import liquid
from centrifuge_scene.racks import cell_centres
from centrifuge_scene.scale import pan_top
from motion import Arm, Blocked
from weigh import DROP, TRAVEL, Weigher, Weighing, grip_height, tube_at

from insertion import baseline
from insertion.geometry import REST_Z

from .place import ForceMeter, Placer
from .rack import Hooks, RackMover, RackTracker

RACK = "sample_rack"
OUT = Path(__file__).resolve().parents[1] / "runs" / "v3"
SEATED_OFF, SEATED_H, SEATED_TILT = 0.003, 0.003, 3.0


def load_policy(name: str):
    if name == "baseline":
        return lambda obs: baseline.act(np, obs)
    from insertion.policy import Policy

    return Policy.load(name)


class MovingWeigher(Weigher):
    """Step 1's Weigher, but the moving rack's tubes are picked and put back by the Placer."""

    def __init__(self, arm: Arm, placer: Placer):
        super().__init__(arm)
        self.placer = placer
        self.placings = []

    def weigh(self, rack: str, cell: int) -> Weighing:
        if rack != self.placer.rack:
            return super().weigh(rack, cell)
        arm, p = self.arm, self.placer
        result = Weighing(rack, cell)
        start = arm.time
        try:
            xy, _ = p.tracker.cell(cell)
            tube = tube_at(arm, xy)
            turn, _ = self.rack_turn(xy, tube)
            result.turn_rack_deg = round(math.degrees(turn) % 180, 1)
            p.pick(cell, tube, turn)

            # The balance, as Step 1 does it (weigh.Weigher.weigh).
            t_hold, _ = self.holder_turn()
            above = np.array([*self.holder_xy, TRAVEL])
            arm.move_line(above, t_hold)
            arm.move_line(np.array([*self.holder_xy, grip_height(pan_top()) + DROP]), allow=self.on_balance)
            arm.open()
            arm.move_line(above, allow=(tube,))
            result.grams, result.steady, result.readings = self.read_steady()
            arm.move_line(np.array([*self.holder_xy, grip_height(pan_top())]), allow=(tube,))
            arm.close_on(tube)
            arm.move_line(above, allow=self.on_balance)

            placing = p.put_back(cell, tube, turn)
            self.placings.append(placing)
            if not placing.ok:
                raise Blocked(f"put back: {placing.why}")
        except Blocked as e:
            result.error = str(e)
        result.seconds = arm.time - start
        return result


def examine(model, data, truth, mover: RackMover) -> dict:
    """Where every tube stands, against where it should (the simulator's truth: the examiner only)."""
    out = {}
    rack_xy = mover.home[:2] + mover.offset
    for name, (rack, cell) in truth.cells.items():
        b = model.body(name).id
        if rack == mover.rack:
            centre = np.array(cell_centres(tuple(rack_xy))[cell])
        else:
            centre = np.array(cell_centres(tuple(model.body(rack).pos[:2]))[cell])
        tip = data.xpos[b]
        lean = math.degrees(math.acos(np.clip(data.xmat[b].reshape(3, 3)[2, 2], -1, 1)))
        off = float(np.linalg.norm(tip[:2] - centre))
        dh = float(tip[2] - REST_Z)
        out[name] = {
            "seated": off < SEATED_OFF and abs(dh) < SEATED_H and lean < SEATED_TILT,
            "off_mm": round(off * 1000, 2),
            "height_mm": round(dh * 1000, 2),
            "lean_deg": round(lean, 2),
        }
    return out


def run_seed(job) -> dict:
    seed, policy_name = job
    import test_scenes

    t0 = time.time()
    model, data, truth = test_scenes.build(seed, changed=False, moving_racks=(RACK,))
    arm = Arm(model, data)
    mover = RackMover(model, data, RACK, seed)
    tracker = RackTracker(mover, seed)
    meter = ForceMeter(model, data)
    arm.on_step = Hooks(mover, tracker, meter)
    placer = Placer(arm, mover, tracker, meter, load_policy(policy_name), RACK)
    weigher = MovingWeigher(arm, placer)
    spilled_before = liquid.spilled(model, data, truth.tubes)
    samples = sorted((cell for name, (rack, cell) in truth.cells.items() if rack == RACK))
    weighings = weigher.weigh_all([(RACK, c) for c in samples])
    mover.freeze()
    arm.wait(1.0)
    seen = examine(model, data, truth, mover)
    in_rack = [n for n, (r, _) in truth.cells.items() if r == RACK]
    others = [n for n in truth.cells if n not in in_rack]
    return {
        "seed": seed,
        "policy": policy_name,
        "errors": [w.error for w in weighings if w.error],
        "weighed": sum(w.ok for w in weighings),
        "samples": len(samples),
        "placings": [{k: v for k, v in p.__dict__.items() if k != "steps"} for p in weigher.placings],
        "seated": sum(seen[n]["seated"] for n in in_rack),
        "tubes_in_rack": len(in_rack),
        "others_moved": [n for n in others if not seen[n]["seated"]],
        "tubes": seen,
        "rack_moves": mover.log,
        "tracker_errors": {k: np.asarray(v).round(4).tolist() for k, v in tracker.errors.items()},
        "balls_spilled": int(liquid.spilled(model, data, truth.tubes) - spilled_before),
        "sim_seconds": round(arm.time, 1),
        "wall_seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="baseline", help="baseline, or a policy.npz")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--workers", type=int, default=1, help="at most 4 on this Mac")
    p.add_argument("--name", default="")
    a = p.parse_args()
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run_seed, [(s, a.policy) for s in a.seeds]):
            rows.append(r)
            print(
                f"seed {r['seed']:2d}: {r['seated']} of {r['tubes_in_rack']} in the moving rack seated; "
                f"weighed {r['weighed']} of {r['samples']}; others moved {r['others_moved']}; "
                f"spilled {r['balls_spilled']}; {r['wall_seconds']:.0f} s  {'; '.join(r['errors'])}",
                flush=True,
            )
    OUT.mkdir(parents=True, exist_ok=True)
    name = a.name or ("baseline" if a.policy == "baseline" else Path(a.policy).parent.name)
    (OUT / f"step1_{name}.json").write_text(json.dumps(rows, indent=1, default=str))
    placings = [pl for r in rows for pl in r["placings"]]
    seated, tubes = sum(r["seated"] for r in rows), sum(r["tubes_in_rack"] for r in rows)
    print(
        f"\n{seated} of {tubes} tubes seated in the moving rack; "
        f"{sum(pl['ok'] for pl in placings)} of {len(placings)} put backs let go; "
        f"peak push median {np.median([pl['peak_push_n'] for pl in placings] or [0]):.2f} N"
    )


if __name__ == "__main__":
    main()
