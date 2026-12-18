"""The put-back check's test: the end of a job made straight away, right or wrong on purpose, then the check.

Each test scene is a v1 scene as built (both arms at home, the tubes in their cells), with the job's receiver
set by hand where the put back would have left it: in the cell the put back plans for it (the destination
rack, or the check rack), or wrong on purpose. The source stays in its own cell (it holds the liquid: it is
not moved by hand). Then 1 s of simulation lets every tube fall and settle, and the check looks. About 1 s
a scene instead of 2.5 minutes for a whole run.

    normal      in its planned cell, as the put back leaves it: let go 2 mm up, up to 2.5 mm off its centre
                and tipped up to 7 degrees, so it comes to rest against the side of the cell as real put
                backs do (they lean up to 7.8 degrees)
    high        let go 10 mm above its cell
    off         let go 4 to 16 mm off its cell's centre, 3 mm up (far off, it rests on the rack between cells)
    lean        let go tipped 5 to 15 degrees, 5 mm up
    wrong_cell  in the next free cell of the same rack
    table       lying on the table beside the racks
    across      lying across the top of the destination rack
    gone        not on the table at all (stands in for: still in the hand, or lost)
    knocked     a tube nobody moved knocked over onto the table (the receiver itself is right)

The simulator grades only: is the receiver standing in its planned cell (its bottom within 5 mm of the cell's
centre, under 8 degrees from upright, fully down: Step 3's own test), and does every other tube still stand
where it stood?

    python -m placed.evaluate --scenes 20 --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

CASES = ("normal", "high", "off", "lean", "wrong_cell", "table", "across", "gone", "knocked")
OUT = Path(__file__).resolve().parents[1] / "runs" / "placed"


def _set(model, data, tube: str, pos, quat=(1.0, 0.0, 0.0, 0.0)) -> None:
    adr = model.jnt_qposadr[model.body(tube).jntadr[0]]
    data.qpos[adr : adr + 3] = pos
    data.qpos[adr + 3 : adr + 7] = quat
    dof = model.jnt_dofadr[model.body(tube).jntadr[0]]
    data.qvel[dof : dof + 6] = 0.0


def _turn(axis, deg: float):
    a = np.radians(deg) / 2
    return (np.cos(a), *(np.sin(a) * np.asarray(axis, float)))


def one(job: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    import mujoco
    from carry.episode import RECEIVER_ARM, prepare
    from carry.perceive import Perception
    from lab_scene import scene as lab
    from lab_scene.settings import LAYOUT, RACK
    from PIL import Image
    from putback.upright import lean
    from putback.workflow import FLOOR, options, step0

    from recovery import scene

    from .check import judge, places
    from .live import PutCheck

    case, seed, to_check, picture_dir = job
    rng = np.random.default_rng(seed * 31 + CASES.index(case))
    truth0 = lab.build(seed)[1]
    sources = sorted(n for n in truth0.containers if n.startswith("source"))
    receivers = sorted(n for n in truth0.containers if n.startswith("receiver"))
    source, receiver = sources[rng.integers(3)], receivers[rng.integers(3)]

    # What the robot knows: Step 0 before the job (as Step 3 uses it), and the cells the put back plans.
    seen0 = step0(seed, source, Perception())
    model, _ = scene.build(seed)
    data = mujoco.MjData(model)
    prepare(model, data)
    to_source, to_destination = options(
        seen0["table"], seen0["picked"], data.body(f"{RECEIVER_ARM}/base").xpos
    )
    if to_check:
        base = data.body(f"{RECEIVER_ARM}/base").xpos
        cells = scene.check_cells()
        order = sorted(range(len(cells)), key=lambda i: np.linalg.norm(cells[i][:2] - base[:2]))
        slots = [(i, cells[i], "check_rack") for i in order]
    else:
        slots = to_destination
    cell, bottom, rack = slots[0]
    planned = {
        "source": ("source_rack", to_source[0][0], np.asarray(to_source[0][1], float)),
        "receiver": (rack, int(cell), np.asarray(bottom, float)),
    }
    starts = {n: data.body(n).xpos.copy() for n in truth0.containers}

    # The end of the job: the receiver where the case puts it.
    bottom = np.asarray(bottom, float)
    lying = _turn((1, 0, 0), 90)
    if case == "normal" or case == "knocked":
        a = rng.uniform(0, 2 * np.pi)
        u = np.array([np.cos(a), np.sin(a)])
        tip = _turn((-u[1], u[0], 0), rng.uniform(0, 7))  # its top tips towards u, its bottom slides that way
        _set(model, data, receiver, bottom + [*(u * rng.uniform(0, 0.0025)), 0.002], tip)
    elif case == "high":
        _set(model, data, receiver, bottom + [0, 0, 0.010])
    elif case == "off":
        a = rng.uniform(0, 2 * np.pi)
        _set(
            model,
            data,
            receiver,
            bottom + [*(np.array([np.cos(a), np.sin(a)]) * rng.uniform(0.004, 0.016)), 0.003],
        )
    elif case == "lean":
        a = rng.uniform(0, 2 * np.pi)
        _set(
            model,
            data,
            receiver,
            bottom + [0, 0, 0.005],
            _turn((np.cos(a), np.sin(a), 0), rng.uniform(5, 15)),
        )
    elif case == "wrong_cell":
        nxt = min(slots[1:], key=lambda s: np.linalg.norm(np.asarray(s[1])[:2] - bottom[:2]))
        _set(model, data, receiver, np.asarray(nxt[1], float) + [0, 0, 0.001])
    elif case == "table":
        x = LAYOUT.destination_rack[0] - 0.13 + rng.uniform(-0.01, 0.01)
        _set(model, data, receiver, [x, LAYOUT.destination_rack[1] + rng.uniform(-0.04, 0.04), 0.013], lying)
    elif case == "across":
        x, y = LAYOUT.destination_rack
        _set(model, data, receiver, [x + rng.uniform(-0.03, 0.03), y + 0.05, RACK.height + 0.014], lying)
    elif case == "gone":
        _set(model, data, receiver, [3.0, 3.0, 0.013], lying)
    if case == "knocked":
        other = [r for r in receivers if r != receiver][int(rng.integers(2))]
        x = LAYOUT.empty_rack[0] - 0.13 + rng.uniform(-0.01, 0.01)
        _set(model, data, other, [x, LAYOUT.empty_rack[1] + rng.uniform(-0.04, 0.04), 0.013], lying)
    mujoco.mj_forward(model, data)
    lab.settle(model, data, 1.0)

    # The check (never the simulator).
    check = PutCheck()
    before, source_start, receiver_start = check.before(seed, source, receiver)
    check.where = places(before, source_start, receiver_start, planned)
    check.seen = check.looker.look(model, data)
    check.result = judge(check.where, check.seen.tubes)

    # The grade (the simulator).
    def standing(tube, xy):
        b = data.body(tube).xpos
        return bool(
            np.linalg.norm(b[:2] - xy[:2]) < 0.005 and lean(data, tube) < 8.0 and abs(b[2] - FLOOR) < 0.004
        )

    wrong = []
    if not standing(receiver, bottom):
        b = data.body(receiver).xpos
        wrong.append(
            f"receiver: {np.linalg.norm(b[:2] - bottom[:2]) * 1000:.0f} mm off, "
            f"{lean(data, receiver):.0f} deg, {(b[2] - FLOOR) * 1000:.0f} mm up"
        )
    for n in truth0.containers:
        if n != receiver and not standing(n, starts[n]):
            wrong.append(f"{n} moved")
    if picture_dir is not None:
        Image.fromarray(check.picture()).save(
            picture_dir / f"{case}_{'check' if to_check else 'dest'}_{seed}.png"
        )
    return {
        "case": case,
        "seed": seed,
        "rack": rack,
        "truly_right": not wrong,
        "truth": wrong,
        "check_ok": check.result["ok"],
        "problems": check.result["problems"],
        "rows": check.result["rows"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    parser.add_argument(
        "--scenes", type=int, default=20, help="scenes per case (the normal case: 5 times as many)"
    )
    parser.add_argument("--first-seed", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pictures", type=int, default=2, help="pictures saved per case")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pictures").mkdir(exist_ok=True)
    jobs = []
    for case in args.cases:
        n = args.scenes * (5 if case == "normal" else 1)
        for k in range(n):
            seed = args.first_seed + k
            jobs.append((case, seed, k % 2 == 1, args.out / "pictures" if k < args.pictures else None))
    t0 = time.time()
    print(f"{len(jobs)} scenes, {args.workers} at a time", flush=True)
    results = []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        for r in pool.imap_unordered(one, jobs):
            results.append(r)
    (args.out / "results.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in results))
    print(f"{time.time() - t0:.0f} s\n")
    head = ("case", "scenes", "truly wrong", "caught", "missed", "false alarms")
    print(f"{head[0]:12s}" + "".join(f" {h:>12s}" for h in head[1:]))
    for case in args.cases:
        rs = [r for r in results if r["case"] == case]
        bad = [r for r in rs if not r["truly_right"]]
        caught = sum(not r["check_ok"] for r in bad)
        false = sum(not r["check_ok"] for r in rs if r["truly_right"])
        counts = (len(rs), len(bad), caught, len(bad) - caught, false)
        print(f"{case:12s}" + "".join(f" {n:12d}" for n in counts))


if __name__ == "__main__":
    main()
