"""The spill watcher's dataset: pours with and without spills, filmed by the tray camera.

Each pour is one saved Step 1b start (both tubes at the pouring point) poured with Step 4's session, with no
recovery, so a spill made on purpose runs its course. The pour reads the simulator's true count (as a perfect
scale), because the balls' colour changes from pour to pour and the level network only knows blue balls.
What changes from pour to pour:

    ball colour     40 % the usual blue; 60 % any other colour, not green like the tray (a green ball on a
                    green tray cannot be seen by anything)
    balls already   half the pours start with 1 to 12 balls already lying in the tray, from an earlier
    in the tray     spill (taken from the spare tubes in the source rack), so the watcher learns to count
                    all the balls, not only new ones
    the spill       none (25 %); the lip pushed 1.5 to 4.5 mm aside for 0.5 to 3 s (35 %); a sudden tip
                    (25 %); the receiver jumps 3 to 6 mm and stays (15 %: big spills)
    target          35 to 65 %, so the arms are in different places

Every 0.25 s of simulated time, from the move in to 1 s after the pour, it keeps the watcher's picture
(spill.camera), the true number of balls in the tray, how many of them the camera can see, and where each
one is in the picture. Pictures and labels go to data/spill/<split>/<name>.npz (not in git).

    python -m spill.record --pours 40 10 10 --workers 4
"""

from __future__ import annotations

import argparse
import colorsys
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "spill"
SPLITS = {"train": range(100, 140), "val": range(140, 150), "test": range(150, 160)}
EVERY = 0.25  # s between pictures
BLUE = (0.15, 0.45, 0.95)
TRAY_HUE = (0.22, 0.50)  # hues too close to the tray's green (0.37) are not used


def plan(pours: dict[str, int], seed: int = 0) -> list[dict]:
    from recovery.session import STARTS

    rng = np.random.default_rng(seed)
    jobs = []
    for split, n in pours.items():
        starts = sorted(p.stem for p in STARTS.glob("*.npy") if int(p.stem[4:7]) in SPLITS[split])
        picked = rng.choice(starts, size=n, replace=n > len(starts))
        for i, start in enumerate(picked):
            r = rng.random()
            if r < 0.25:
                fault = None
            elif r < 0.60:
                fault = dict(
                    kind="push_lip",
                    at_pct=rng.uniform(5, 40),
                    seconds=rng.uniform(0.5, 3.0),
                    size=float(rng.uniform(0.0015, 0.0045) * rng.choice([-1, 1])),
                )
            elif r < 0.85:
                fault = dict(
                    kind="rush",
                    at_pct=rng.uniform(10, 40),
                    seconds=rng.uniform(0.4, 1.0),
                    size=rng.uniform(5, 14),
                )
            else:
                fault = dict(kind="jump_receiver", at_pct=rng.uniform(10, 40), size=rng.uniform(0.003, 0.006))
            if rng.random() < 0.4:
                colour = BLUE
            elif rng.random() < 0.1:  # grey to white
                v = rng.uniform(0.35, 0.95)
                colour = (v, v, v)
            else:
                hue = rng.uniform(TRAY_HUE[1], 1 + TRAY_HUE[0]) % 1.0
                colour = colorsys.hsv_to_rgb(hue, rng.uniform(0.5, 1.0), rng.uniform(0.45, 1.0))
            already = 0 if rng.random() < 0.5 else int(rng.integers(1, 13))
            jobs.append(
                dict(
                    name=f"{split}_{i:03d}_{start}",
                    split=split,
                    start=str(start),
                    fault=fault,
                    colour=[round(float(c), 3) for c in colour],
                    already=already,
                    target=round(float(rng.uniform(35, 65)), 1),
                    seed=int(rng.integers(1 << 30)),
                )
            )
    return jobs


def run(job: dict) -> dict:
    # The simulation before PyTorch (recovery.run: the other way round, two OpenMP libraries load).
    import torch
    from pour.pour import Blocked

    from recovery import faults, scene
    from recovery.jobsheet import JobSheet
    from recovery.session import STARTS, Session, Stop

    torch.set_num_threads(1)

    from .camera import TrayCamera

    class Recorder(Session):
        def step(self) -> None:
            super().step()
            if self.steps % self.every == 0:
                self.snap()

        def snap(self) -> None:
            d = self.data
            in_tray = self.ball_ids[scene.in_tray(d, self.ball_ids)]
            image = self.tray_cam.full(d)
            seg = self.tray_cam.segment(d)
            bx0, by0, bx1, by1 = self.tray_cam.box
            seen = seg[by0:by1, bx0:bx1][self.tray_cam.mask_full]
            geoms, px = np.unique(seen, return_counts=True)
            visible = {int(self.geom_body.get(int(g), -1)) for g, n in zip(geoms, px, strict=True) if n >= 4}
            points = np.array([self.tray_cam.to_crop(self.tray_cam.project(d, d.xpos[b])) for b in in_tray])
            self.rec["images"].append(self.tray_cam.crop(image))
            self.rec["count"].append(len(in_tray))
            self.rec["visible"].append(len(visible & set(in_tray.tolist())))
            self.rec["points"].append(points.reshape(-1, 2).astype(np.float32))
            self.rec["time"].append(d.time - self.t0)
            self.rec["phase"].append(self.phase)

    fault = faults.Fault(**job["fault"]) if job["fault"] else None
    s = Recorder(STARTS / f"{job['start']}.npy", JobSheet(target_pct=job["target"]), fault, recover=False)
    m, d = s.model, s.data
    s.use_scale = True  # the pour reads the true count: the level network knows only blue balls
    s.ball_ids = np.asarray(s.balls.ids)
    ball_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in set(s.ball_ids.tolist())]
    s.geom_body = {g: int(m.geom_bodyid[g]) for g in ball_geoms}
    m.geom_rgba[ball_geoms, :3] = job["colour"]
    rng = np.random.default_rng(job["seed"])
    if job["already"]:
        _scatter(m, d, s, rng, job["already"])
    s.tray_cam = TrayCamera(m, d)
    s.every = round(EVERY / m.opt.timestep)
    s.rec = {k: [] for k in ("images", "count", "visible", "points", "time", "phase")}
    s.snap()
    ended = "done"
    try:
        s.pour()
    except (Stop, Blocked) as e:
        ended = f"{type(e).__name__}: {e}"
    s.watching = False
    s.phase = "after"
    s.settle(1.0)
    s.tray_cam.close()
    out = OUT / job["split"]
    out.mkdir(parents=True, exist_ok=True)
    pts = s.rec["points"]
    np.savez_compressed(
        out / f"{job['name']}.npz",
        images=np.stack(s.rec["images"]),
        count=np.array(s.rec["count"], np.int16),
        visible=np.array(s.rec["visible"], np.int16),
        points=np.concatenate(pts) if any(len(p) for p in pts) else np.zeros((0, 2), np.float32),
        points_frame=np.concatenate([np.full(len(p), i, np.int32) for i, p in enumerate(pts)]),
        time=np.array(s.rec["time"], np.float32),
        mask=s.tray_cam.mask,
    )
    meta = dict(job, ended=ended, frames=len(pts), final_count=int(s.rec["count"][-1]), balls=s.counts_now())
    (out / f"{job['name']}.json").write_text(json.dumps(meta, indent=1))
    return meta


def _scatter(m, d, s, rng, n: int) -> None:
    """Lay ``n`` balls from the spare tubes (not the pour's source or receiver) on the tray's floor."""
    import mujoco

    from recovery import scene

    spare = ~(s.balls.inside(d, s.source) | s.balls.inside(d, s.receiver)) & (d.xpos[s.ball_ids, 2] < 0.15)
    spare &= ~scene.in_tray(d, s.ball_ids)
    pick = rng.choice(s.ball_ids[spare], size=min(n, int(spare.sum())), replace=False)
    hx, hy = scene.TRAY_HALF
    cx, cy = scene.TRAY_CENTRE
    placed: list[np.ndarray] = []
    r = 0.0035
    for b in pick:
        for _ in range(200):
            p = np.array([cx + rng.uniform(-hx + r, hx - r), cy + rng.uniform(-hy + r, hy - r)])
            if all(np.linalg.norm(p - q) > 2.2 * r for q in placed):
                break
        placed.append(p)
        j = m.body_jntadr[b]
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        d.qpos[a : a + 3] = (p[0], p[1], scene.TRAY_FLOOR + r + 0.0005)
        d.qpos[a + 3 : a + 7] = (1, 0, 0, 0)
        d.qvel[v : v + 6] = 0
    mujoco.mj_forward(m, d)


def _job(job: dict) -> dict:
    t = time.time()
    try:
        meta = run(job)
    except Exception as e:  # one broken pour must not stop the others
        import traceback

        return dict(job, ended=f"crashed: {e!r}", trace=traceback.format_exc())
    meta["wall_s"] = round(time.time() - t)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pours", nargs=3, type=int, default=[40, 10, 10], metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="only these job names (for a quick try)")
    args = parser.parse_args()
    jobs = plan(dict(zip(("train", "val", "test"), args.pours, strict=True)))
    if args.only:
        jobs = [j for j in jobs if j["name"] in args.only]
    todo = [j for j in jobs if not (OUT / j["split"] / f"{j['name']}.npz").exists()]
    print(f"{len(jobs)} pours, {len(todo)} to record, {args.workers} at a time", flush=True)
    t0 = time.time()
    # A fresh process for every pour: the renderers keep no state from one pour to the next.
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for k, meta in enumerate(pool.imap_unordered(_job, todo), 1):
            print(
                f"{k}/{len(todo)}  {time.time() - t0:5.0f} s  {meta['name']}  {meta.get('ended')}  "
                f"frames {meta.get('frames')}  in tray at the end {meta.get('final_count')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
