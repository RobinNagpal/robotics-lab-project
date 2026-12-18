"""Test of the pick check: Step 1b picks, normal and with the tube made to drop, the check on.

A drop is made by taking all the grip out of one arm's finger pads (friction 0) once its gripper has risen
``at_mm`` in the lift: the tube falls back into its rack, as a tube does when the grip slips. Normal runs go
all the way to "in place" (both tubes at the pouring point), so they also show false alarms in the carry.

The simulator's truth (is the tube touching both fingers, how high it is) is read only to grade the check.

    python -m pick.run --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "pick"

# (seed, tube size in m, None or (arm, rise in mm before the drop))
NORMAL = [(s, 0.15, None) for s in (1, 2, 3, 4, 5, 6)] + [(s, 0.2, None) for s in (1, 3)]
DROPS = (
    [(s, 0.15, ("arm1", h)) for s in (1, 2, 3) for h in (10, 20, 50)]
    + [(1, 0.15, ("arm2", 20)), (2, 0.15, ("arm2", 50))]
    + [(s, 0.2, ("arm1", 20)) for s in (1, 3)]
)


def run(job: tuple) -> dict:
    import mujoco
    import torch
    from carry import episode as ep
    from carry import motion
    from lab_scene import scene as lab

    from recovery.repick import _held

    from .watch import Checked

    torch.set_num_threads(1)
    seed, size, drop = job
    global _tools
    if "_tools" not in globals():
        _tools = (ep.Perception(), ep.load_net())

    class Test(Checked):
        """Checked, with the drop made on purpose, and the truth kept for grading."""

        def closed(self, arm):
            self.lift_from[arm] = motion.pinch(self.data, arm)[2]
            super().closed(arm)

        def _watched(self, script, arm):
            for step in super()._watched(script, arm):
                if drop and arm == drop[0] and arm in self.lift_from and arm not in self.dropped:
                    rise = motion.pinch(self.data, arm)[2] - self.lift_from[arm]
                    if rise >= drop[1] / 1000:
                        pads = [
                            g
                            for g in range(self.model.ngeom)
                            if self.model.geom(g).name.startswith(f"{arm}/")
                            and self.model.geom(g).name.split("/")[-1] in lab.PAD_GEOMS
                        ]
                        self.model.geom_friction[pads, 0] = 0.0
                        self.dropped[arm] = self.data.time
                yield step

    model, truth = lab.build(seed)
    data = mujoco.MjData(model)
    ep.prepare(model, data)
    c = Test(model, data, *_tools)
    c.containers = truth.containers
    c.lift_from, c.dropped = {}, {}
    start = time.time()
    r = c.run([size] + [s for s in (0.1, 0.15, 0.2) if s != size])
    tubes = {ep.SOURCE_ARM: "source", ep.RECEIVER_ARM: "receiver"}
    arms = {}
    for arm, feel in c.feel.items():
        name = c.holding.get(arm)
        arms[arm] = {
            "tube": tubes[arm],
            "opening_at_close_mm": round(feel.at_close * 1000, 2) if feel.at_close else None,
            "alarm_s_after_drop": round(feel.alarm_at - c.dropped[arm], 2)
            if feel.alarm_at and arm in c.dropped
            else None,
            # truth, for grading only
            "held_at_end": bool(name and _held(model, data, arm, name)),
            "tube_height_mm": round(float(data.body(name).xpos[2]) * 1000, 1) if name else None,
        }
    alarm = r.get("failure") if r.get("failure", "") and r["failure"].startswith("R27") else None
    return {
        "seed": seed,
        "size": size,
        "drop": list(drop) if drop else None,
        "alarm": alarm,
        "failure": r.get("failure"),
        "done": r.get("done"),
        "arms": arms,
        "log": r.get("log"),
        "wall_seconds": round(time.time() - start, 1),
    }


def verdict(r: dict) -> str:
    if r["drop"] is None:
        if r["alarm"]:
            return "FALSE ALARM"
        return "ok" if r["done"] else f"ok (no alarm; run failed: {r['failure']})"
    arm = r["drop"][0]
    if r["alarm"] and f"R27: {arm} " in r["alarm"]:
        return "caught"
    if arm not in r["arms"]:
        return f"no drop made (run ended first: {r['failure']})"
    return "MISSED"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", choices=("normal", "drops"), default=None)
    p.add_argument("--out", type=Path, default=RUNS / "test.jsonl")
    a = p.parse_args()
    jobs = (NORMAL if a.only != "drops" else []) + (DROPS if a.only != "normal" else [])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool, a.out.open("w") as f:
        for r in pool.imap_unordered(run, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            d = f"drop {r['drop'][0]} at {r['drop'][1]} mm" if r["drop"] else "normal"
            print(
                f"seed {r['seed']} {r['size'] * 1000:.0f} mm {d}: {verdict(r)}  {r['alarm'] or ''}",
                flush=True,
            )
    print(f"{len(jobs)} runs in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
