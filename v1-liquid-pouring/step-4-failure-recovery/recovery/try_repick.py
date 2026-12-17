"""Try the re-pick on saved starts: a partial pour, ``repick.again``, then a short pour with the new hold.

For each start: pour to 30 % (read by the true count; the source keeps the rest), put the source back
and pick it again, then check that Arm B holds it, that Arm A's fingers did not move, that nothing new
touched Arm A or its receiver (balls aside), that no ball left the source, and that the pour's way in
can be planned; then pour about 5 more balls with the new hold.

    python -m recovery.try_repick --starts seed150_size200 seed151_size150 --workers 2
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STARTS = ROOT / "step-2-pour" / "data" / "starts"
DEFAULT_STARTS = ("seed150_size200", "seed151_size150", "seed153_size200")
# m: Arm A's fingers may move this little while Arm B works. (The receiver itself also slides slowly down
# in them on its own, about 4 mm a minute whatever Arm B does; reported, not failed.)
STILL = 0.002


class Watcher:
    """One simulation step, noting how far the receiver and Arm A's fingers move, and what touches them.

    Arm B's fingers may already touch Arm A's lightly when a pour with medium tubes ends; what touches in
    the first 0.1 s is kept apart (``at_start``) as the pour's own touching."""

    def __init__(self, sim: dict):
        self.model, self.data = sim["model"], sim["data"]
        receiver = sim["meta"]["receiver"]
        self.height = sim["containers"][receiver].height
        self.body = self.model.body(receiver).id
        self.rim0 = self.rim()
        self.pinch0 = self.pinch()
        self.moved = 0.0  # the receiver's rim, m
        self.fingers = 0.0  # Arm A's pinch point: if it moves, something pushed Arm A
        # What touched the receiver (not Arm A, not a ball), or Arm A, -> when it first did.
        self.touched: dict[str, float] = {}
        self.at_start: set[str] = set()
        self.t0 = self.data.time
        self.steps = 0

    def rim(self) -> np.ndarray:
        b = self.data.body(self.body)
        return b.xpos + b.xmat.reshape(3, 3)[:, 2] * self.height

    def pinch(self) -> np.ndarray:
        from lab_scene import scene as lab

        return self.data.site(lab.pinch_site("arm2")).xpos.copy()

    def __call__(self) -> None:
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.steps % 5:
            return
        self.moved = max(self.moved, float(np.linalg.norm(self.rim() - self.rim0)))
        self.fingers = max(self.fingers, float(np.linalg.norm(self.pinch() - self.pinch0)))
        for c in self.data.contact[: self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            n1, n2 = self.model.body(b1).name, self.model.body(b2).name
            for a, b in ((n1, n2), (n2, n1)):
                mine = a.startswith("arm2/") or self.model.body(a).id == self.body
                if mine and not b.startswith(("arm2/", "ball")) and self.model.body(b).id != self.body:
                    key = f"{b} - {a}"
                    if self.data.time - self.t0 < 0.1:
                        self.at_start.add(key)
                    elif key not in self.at_start:
                        self.touched.setdefault(key, round(float(self.data.time - self.t0), 2))


def try_one(name: str) -> dict:
    import torch
    from carry.perceive import Perception
    from pour import pour
    from putback.workflow import step0

    from . import repick

    torch.set_num_threads(1)
    start = STARTS / f"{name}.npy"
    meta = json.loads(start.with_suffix(".json").read_text())
    seen = step0(meta["seed"], meta["source"], Perception())
    sim: dict = {}
    wall = time.time()
    poured, _ = pour.run(start, 30, record=False, sim=sim)
    out = {"start": name, "pour": {k: poured[k] for k in ("failure", "balls", "stopped_at_deg")}}
    out["turned_in_pour_deg"] = round(sim["tilter"].turned(sim["data"], meta["source"]), 1)
    watch = Watcher(sim)
    report = repick.again(sim, seen, watch)
    out["again"] = report
    out["receiver_max_moved_mm"] = round(watch.moved * 1000, 2)
    out["arm_a_max_moved_mm"] = round(watch.fingers * 1000, 2)
    out["touched_arm_a"] = dict(watch.touched)
    out["touching_at_start"] = sorted(watch.at_start)
    out["passed"] = bool(
        report["ok"]
        and report["source_held"]
        and report["balls_lost"] == 0
        and watch.fingers <= STILL
        and not watch.touched
    )
    if report["ok"]:
        out["pour_more"] = repick.pour_more(sim, watch)
        out["pour_more"]["arm_a_max_moved_mm"] = round(watch.fingers * 1000, 2)
        out["pour_more"]["touched_arm_a"] = dict(watch.touched)
    out["wall_seconds"] = round(time.time() - wall, 1)
    return out


def _job(name: str) -> dict:
    try:
        return try_one(name)
    except Exception as e:  # one crash should not stop the others
        import traceback

        return {"start": name, "passed": False, "crashed": repr(e), "trace": traceback.format_exc()[-2000:]}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--starts", nargs="+", default=list(DEFAULT_STARTS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("runs/repick"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(args.starts))) as pool:
        for r in pool.imap_unordered(_job, args.starts):
            (args.out / f"{r['start']}.json").write_text(json.dumps(r, indent=1, default=str))
            a = r.get("again", {})
            line = {
                "start": r["start"],
                "passed": r["passed"],
                "failure": a.get("failure") or r.get("crashed"),
                "balls_lost": a.get("balls_lost"),
                "receiver_moved_mm": r.get("receiver_max_moved_mm"),
                "slid_mm": a.get("receiver_slid_in_fingers_mm"),
                "arm_a_moved_mm": r.get("arm_a_max_moved_mm"),
                "touched": r.get("touched_arm_a"),
                "lip_raised_mm": a.get("lip_raised_mm"),
                "grip": a.get("grip"),
                "sim_s": a.get("sim_seconds"),
                "pour_more": r.get("pour_more"),
            }
            print(f"{time.time() - t0:.0f} s {json.dumps(line, default=str)}", flush=True)


if __name__ == "__main__":
    main()
