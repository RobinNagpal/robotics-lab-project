"""Medium-tube runs for the tube-in-the-fingers work: what Arm B feels, with or without the cheat.

Two kinds of run, each from a saved Step 1b start (both tubes at the pouring point), no recovery:

    pour    Step 2's whole pour to the target (with top-ups), reading the scale; did it end in 48 to 52 %,
            did it spill, how far was the lip from its place
    probe   tip slowly (FIND_RATE) until the first ball lands in the receiver, go on tipping at the pour's
            rate for PROBE_SECONDS to see how fast the balls come at each angle, then tip back. One point of
            the "normal pattern": at this fill, the balls start at this arm angle

``fill`` (share of a full source) takes balls out first; ``fault`` makes a Phase 1 failure (recovery.faults),
e.g. the tube turned in the fingers. One JSON per run, with every 0.1 s of feel (grip.sense), to ``--out``.

    python -m grip.run --plan nocheat --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "grip"
PROBE_SECONDS = 3.0
TEST = [f"seed{s}_size150" for s in (150, 151, 152, 153, 154, 156, 158)]  # 155/157/159 repeat other scenes
# Real medium tubes only: some "size150" starts hold a large tube (Step 1b got a 200 mm one; meta["size"]).
TABLE = [f"seed{s}_size150" for s in (102, 103, 104, 105, 106, 108, 109, 110)]


def run(job: dict) -> dict:
    import torch
    from pour.pour import BACK_RATE, FIND_RATE, MAX_TILT, POUR_RATE, REST_TILT, Blocked

    from recovery import faults
    from recovery.jobsheet import JobSheet
    from recovery.session import STARTS, Stop

    torch.set_num_threads(1)
    from .sense import Feeling

    fault = faults.Fault(**job["fault"]) if job.get("fault") else None
    s = Feeling(
        STARTS / f"{job['start']}.npy",
        JobSheet(target_pct=job.get("target", 50.0)),
        fault,
        recover=False,
        measure_only=True,
        cheat=job["cheat"],
    )
    s.use_scale = True  # the pour reads the scale, as a real robot with a scale would
    start_balls = int(s.balls.inside(s.data, s.source).sum())
    if job.get("fill") is not None:
        keep = int(round(job["fill"] * s.source_full))
        if keep > start_balls:
            return dict(job, ended=f"skipped: source holds {start_balls}, {keep} needed")
        s.take_out(keep)
    ended = "done"
    first = None
    try:
        if job["mode"] == "pour":
            s.pour()
        else:
            s.move_in()
            s.before = s.count()
            s.history.append((s.data.time, float(s.count())))
            s.tip_to(MAX_TILT, FIND_RATE, "find flow", until=s.arrived)
            if s.arrived():
                first = dict(tilt=s.tilt_cmd, row=s.feel())
                t_end = s.data.time + PROBE_SECONDS
                s.tip_to(MAX_TILT, POUR_RATE, "pour", until=lambda: s.data.time >= t_end)
            s.tip_to(REST_TILT, BACK_RATE, "tip back")
            s.phase = "settle"
            s.settle()
    except (Stop, Blocked) as e:
        ended = f"{type(e).__name__}: {e}"
    s.phase = "after"
    s.settle(0.5)
    rows = s.rows
    pouring = [r for r in rows if r["phase"] in ("find flow", "pour", "top up")]
    n = s.count()
    out = dict(
        job,
        ended=ended,
        grip_cm=s.meta.get("gripped_below_rim_cm"),
        source_full=s.source_full,
        start_balls=start_balls,
        level_pct=round(s.pct(n), 2),
        in_window=bool(abs(n - s.target) <= s.window),
        spilled=int(s.counts_now()["spilled"] + s.counts_now()["air"]),
        lip_max_mm=max((r["lip_mm"] or 0) for r in pouring) if pouring else None,
        turned_max=max(r["turned"] for r in rows),
        slid_max_mm=max(r["slid_mm"] for r in rows),
        first=first,
        rows=rows,
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    folder = RUNS / job["plan"]
    folder.mkdir(exist_ok=True)
    (folder / f"{job['name']}.json").write_text(json.dumps(out, default=float))
    return out


def plans() -> dict[str, list[dict]]:
    p: dict[str, list[dict]] = {}
    # Step 1: whole medium pours with and without the cheat.
    p["nocheat"] = [
        dict(plan="nocheat", name=f"{st}__{'cheat' if c else 'nocheat'}", start=st, cheat=c, mode="pour")
        for st in TEST
        for c in (True, False)
    ]
    # Step 2: the normal pattern: probes at 10 to 80 % fill, no cheat, on scenes not used for testing.
    p["table"] = [
        dict(plan="table", name=f"{st}__fill{int(f * 100):02d}", start=st, cheat=False, mode="probe", fill=f)
        for st in TABLE
        for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    ]
    # Step 3: turns of 5, 10, 15 degrees (both ways) made while the arm moves in, before any ball flows;
    # probes on the test scenes at three fills, no cheat. And the same probes with no turn, to compare.
    turns = []
    for st in TEST[:4]:
        for f in (0.3, 0.5, 0.7):
            for size in (0, -5, -10, -15, 5, 10, 15):
                fault = None if size == 0 else dict(kind="turn", at_pct=-1.0, seconds=0.5, size=float(size))
                turns.append(
                    dict(
                        plan="turns",
                        name=f"{st}__fill{int(f * 100):02d}__turn{size:+d}",
                        start=st,
                        cheat=False,
                        mode="probe",
                        fill=f,
                        fault=fault,
                        turn=size,
                    )
                )
    p["turns"] = turns
    # Step 3b: the Phase 1 case: the turn made in the middle of the pour (receiver 20 % full), while tipped,
    # where it stays. Whole pours, no cheat.
    p["midturns"] = [
        dict(
            plan="midturns",
            name=f"{st}__turn{size:+d}",
            start=st,
            cheat=False,
            mode="pour",
            fault=None if size == 0 else dict(kind="turn", at_pct=20.0, seconds=0.5, size=float(size)),
            turn=size,
        )
        for st in TEST[:4]
        for size in (0, -5, -10, -15, 5, 10, 15)
    ]
    # Why do probes turn more than whole pours? The same scenes both ways, with and without balls taken out.
    p["check"] = [
        dict(plan="check", name="seed101__pour", start="seed101_size150", cheat=False, mode="pour"),
        dict(plan="check", name="seed101__probe", start="seed101_size150", cheat=False, mode="probe"),
        dict(plan="check", name="seed150__probe", start="seed150_size150", cheat=False, mode="probe"),
        dict(
            plan="check",
            name="seed150__probe_fill80",
            start="seed150_size150",
            cheat=False,
            mode="probe",
            fill=0.8,
        ),
    ]
    return p


def _job(job: dict) -> dict:
    t = time.time()
    try:
        out = run(job)
    except Exception as e:  # one broken run must not stop the others
        import traceback

        out = dict(job, ended=f"crashed: {e!r}", trace=traceback.format_exc())
    out["wall_s"] = round(time.time() - t)
    out.pop("rows", None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--plan", required=True, choices=["nocheat", "table", "turns", "midturns", "check"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    jobs = plans()[args.plan]
    if args.only:
        jobs = [j for j in jobs if j["name"] in args.only]
    todo = [j for j in jobs if not (RUNS / args.plan / f"{j['name']}.json").exists()]
    print(f"{len(jobs)} runs, {len(todo)} to do, {args.workers} at a time", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for k, out in enumerate(pool.imap_unordered(_job, todo), 1):
            first = out.get("first") or {}
            print(
                f"{k}/{len(todo)} {time.time() - t0:5.0f}s {out['name']}: {out.get('ended')} "
                f"level {out.get('level_pct')} in window {out.get('in_window')} spilled {out.get('spilled')} "
                f"lip {out.get('lip_max_mm')} turned {out.get('turned_max')} "
                f"first-ball tilt {first.get('tilt')}",
                flush=True,
            )
    _ = np


if __name__ == "__main__":
    main()
