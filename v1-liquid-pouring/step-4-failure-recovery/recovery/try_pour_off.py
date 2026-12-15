"""Try the pour-off on saved starts: pour to 62 % (too much), then ``pour_off.pour_off`` down to 50 %.

For each start: Step 2's programmed pour (read by the true count) to 62 % in the scene with the recovery parts
(tray, waste beaker, check rack), then the pour-off with a target of 50 % and the pour's own window (2 % of
the tube either side). Reports the rounds, the balls taken out, where they went (waste beaker or elsewhere),
the count at the end against the window, how far the receiver ended from where it was, and the time.

    python -m recovery.try_pour_off --starts seed150_size200 seed151_size150 --workers 2

``--pad-torsion 0.02`` gives both grippers' pads torsional friction (as v3's settings.PAD_TORSION) in this
script's model only, for comparison: without it a large receiver turns in Arm A's fingers when tipped near
level, and the pour-off stops (pour_off.TURN_LIMIT).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import mujoco  # before anything that may load torch: two OpenMP copies abort the process
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STARTS = ROOT / "step-2-pour" / "data" / "starts"
DEFAULT_STARTS = ("seed150_size200", "seed151_size150", "seed153_size200", "seed152_size150")
OVER_PCT, TARGET_PCT = 62.0, 50.0


PAD_GEOMS = ("right_pad1", "right_pad2", "left_pad1", "left_pad2")


def try_one(name: str, pad_torsion: float = 0.0) -> dict:
    from pour import pour

    from . import pour_off, scene

    def load(path):
        """The pour's scene with the tray and the waste beaker (and, if asked, the pads' torsion)."""
        model, data, containers, meta = scene.load(path)
        if pad_torsion:
            for arm in ("arm1", "arm2"):
                for pad in PAD_GEOMS:
                    g = model.geom(f"{arm}/gripper/{pad}").id
                    model.geom_condim[g] = 4
                    model.geom_friction[g, 1] = pad_torsion
        return model, data, containers, meta

    pour.start.load = load
    sim: dict = {}
    wall = time.time()
    poured, _ = pour.run(STARTS / f"{name}.npy", OVER_PCT, record=False, sim=sim)
    model, data = sim["model"], sim["data"]
    rc = sim["containers"][sim["meta"]["receiver"]]
    counts, levels = pour.level_table(rc)
    target = int(round(np.interp(TARGET_PCT, levels, counts)))
    window = pour.window_balls(rc)

    def step() -> None:
        mujoco.mj_step(model, data)

    report = pour_off.pour_off(sim, target, window, step)
    return {
        "start": name,
        "pad_torsion": pad_torsion,
        "pour": {k: poured[k] for k in ("failure", "balls", "level_pct")},
        "pour_off": report,
        "wall_seconds": round(time.time() - wall, 1),
    }


def _job(job: tuple[str, float]) -> dict:
    name, pad_torsion = job
    try:
        return try_one(name, pad_torsion)
    except Exception as e:  # one crash should not stop the others
        import traceback

        return {"start": name, "crashed": repr(e), "trace": traceback.format_exc()[-2000:]}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--starts", nargs="+", default=list(DEFAULT_STARTS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pad-torsion", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=Path("runs/pour_off"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(args.starts))) as pool:
        for r in pool.imap_unordered(_job, [(s, args.pad_torsion) for s in args.starts]):
            (args.out / f"{r['start']}.json").write_text(json.dumps(r, indent=1, default=str))
            p = r.get("pour_off", {})
            line = {
                "start": r["start"],
                "pad_torsion": args.pad_torsion,
                "ok": p.get("ok"),
                "failure": p.get("failure") or r.get("crashed"),
                "poured": r.get("pour", {}).get("balls", {}).get("receiver"),
                "rounds": p.get("rounds"),
                "removed": p.get("removed"),
                "into_waste": p.get("into_waste"),
                "spilled": p.get("spilled"),
                "final": p.get("final_count"),
                "window": [p["target"] - p["window"], p["target"] + p["window"]] if "target" in p else None,
                "back_mm": p.get("receiver_back_mm"),
                "turned_deg": p.get("turned_deg"),
                "arms_touched": p.get("arms_touched"),
                "sim_s": p.get("sim_seconds"),
                "wall_s": r.get("wall_seconds"),
            }
            print(f"{time.time() - t0:.0f} s {json.dumps(line, default=str)}", flush=True)


if __name__ == "__main__":
    main()
