"""The lip watcher's dataset: pours with the lip moved off its place on purpose, filmed by both cameras.

Each pour is one saved Step 1b start, moved in as Step 2 does. Then, for up to 10 s of simulated time:

    the tilt        a new goal every 1 to 2 s, anywhere from 78 to 95 degrees (balls flow from about 81)
    the lip         a new place every 0.6 to 1.5 s: a quarter of the time the planned place, otherwise up to
                    6 mm off it along the pour and sideways, and 3 mm lower to 5 mm higher; reached at 2 cm/s
    the receiver    in half the pours Arm A's hand jumps 2 to 6 mm sideways (failure 5) at some point, so the
                    opening is not always in the same place
    it stops        when the receiver is 80 % full or the source is empty; then it tips back to 70 degrees

Every 0.2 s of simulated time it keeps both watcher pictures (lip.geometry: 128 x 128 each) and the true
places of the lip and of the centre of the receiver's opening (m), and whether a ball or an arm is in front of
the lip on each camera's line of sight. About 50 picture pairs a pour. To data/lip/<split>/<name>.npz (not in
git).

    python -m lip.record --pours 40 10 10 --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "lip"
SPLITS = {"train": range(100, 140), "val": range(140, 150), "test": range(150, 160)}  # Step 1b seeds
EVERY = 0.2  # s between pictures
POUR_SECONDS = 10.0
TILT = (78.0, 95.0)  # degrees
TILT_RATE = 10.0  # degrees a second
OFF_ALONG, OFF_SIDE, OFF_HEIGHT = 0.006, 0.006, (-0.003, 0.005)  # m
OFF_RATE = 0.02  # m a second


def plan(pours: dict[str, int], seed: int = 1) -> list[dict]:
    from recovery.session import STARTS

    rng = np.random.default_rng(seed)
    jobs = []
    for split, n in pours.items():
        starts = sorted(p.stem for p in STARTS.glob("*.npy") if int(p.stem[4:7]) in SPLITS[split])
        picked = rng.choice(starts, size=n, replace=n > len(starts))
        for i, start in enumerate(picked):
            jump = None
            if rng.random() < 0.5:
                jump = dict(
                    kind="jump_receiver",
                    at_pct=float(rng.uniform(0, 30)),
                    size=float(rng.uniform(0.002, 0.006) * rng.choice([-1, 1])),
                )
            jobs.append(
                dict(
                    name=f"{split}_{i:03d}_{start}",
                    split=split,
                    start=str(start),
                    fault=jump,
                    seed=int(rng.integers(1 << 30)),
                )
            )
    return jobs


def run(job: dict) -> dict:
    # The simulation before PyTorch (recovery.run: the other way round, two OpenMP libraries load).
    import mujoco
    import torch
    from pour.pour import Blocked

    from recovery import faults, scene
    from recovery.jobsheet import JobSheet
    from recovery.session import CONTROL, STARTS, Session

    from .geometry import views

    torch.set_num_threads(1)
    vs = views()

    class Recorder(Session):
        def step(self) -> None:
            super().step()
            if self.recording and self.steps % self.every == 0:
                self.snap()

        def snap(self) -> None:
            d = self.data
            lip = self.tilter.lip(d, self.source)
            body = d.body(self.receiver)
            rim = body.xpos + body.xmat.reshape(3, 3)[:, 2] * self.rc.height
            self.rec["pour"].append(vs["pour"].crop(self.camera.full(d)))
            self.lip_renderer._gl_context.make_current()
            self.lip_renderer.update_scene(d, camera=scene.LIP_CAMERA)
            self.rec["lip"].append(vs["lip"].crop(self.lip_renderer.render()))
            self.rec["lip3d"].append(lip)
            self.rec["rim3d"].append(rim)
            self.rec["tilt"].append(self.tilt_cmd)
            self.rec["time"].append(d.time - self.t0)
            self.rec["in_front"].append(
                [_in_front(self.model, d, v.pos, lip, self.source) for v in vs.values()]
            )

    fault = faults.Fault(**job["fault"]) if job["fault"] else None
    s = Recorder(STARTS / f"{job['start']}.npy", JobSheet(target_pct=50.0), fault, recover=False)
    m, d = s.model, s.data
    for name, v in vs.items():  # the maths must match the simulator's own cameras
        cam = m.camera(v.name).id
        assert np.allclose(d.cam_xpos[cam], v.pos, atol=1e-6), name
        assert np.allclose(d.cam_xmat[cam].reshape(3, 3), v.R, atol=1e-5), name
    s.lip_renderer = mujoco.Renderer(m, vs["lip"].H, vs["lip"].W)
    s.every = round(EVERY / m.opt.timestep)
    s.rec = {k: [] for k in ("pour", "lip", "lip3d", "rim3d", "tilt", "time", "in_front")}
    s.recording = False
    rng = np.random.default_rng(job["seed"])
    ended = "done"
    try:
        s.move_in()
        s.recording = True
        _wander(s, rng, CONTROL)
        s.tip_to(70.0, 30.0, "tip back")
        s.settle(0.6)
    except Blocked as e:
        ended = f"Blocked: {e}"
    s.lip_renderer.close()
    out = OUT / job["split"]
    out.mkdir(parents=True, exist_ok=True)
    n = len(s.rec["time"])
    if n:
        np.savez_compressed(
            out / f"{job['name']}.npz",
            pour=np.stack(s.rec["pour"]),
            lip=np.stack(s.rec["lip"]),
            lip3d=np.array(s.rec["lip3d"], np.float64),
            rim3d=np.array(s.rec["rim3d"], np.float64),
            tilt=np.array(s.rec["tilt"], np.float32),
            time=np.array(s.rec["time"], np.float32),
            in_front=np.array(s.rec["in_front"]),  # (n, camera, [ball, arm])
        )
    meta = dict(job, ended=ended, frames=n, receiver=s.receiver, balls=s.counts_now())
    (out / f"{job['name']}.json").write_text(json.dumps(meta, indent=1))
    return meta


def _wander(s, rng: np.random.Generator, control: float) -> None:
    """Tilt and lip place wander as the module's notes say, until 80 % full, the source empty, or time."""
    steps = round(control / s.model.opt.timestep)
    end = s.data.time + POUR_SECONDS
    goal_tilt, next_tilt = s.tilt_cmd, s.data.time
    off, goal_off, next_off = np.zeros(3), np.zeros(3), s.data.time
    s.phase = "pour"
    while s.data.time < end:
        now = s.data.time
        if now >= next_tilt:
            goal_tilt, next_tilt = rng.uniform(*TILT), now + rng.uniform(1.0, 2.0)
        if now >= next_off:
            goal_off = (
                np.zeros(3)
                if rng.random() < 0.25
                else np.array(
                    [
                        rng.uniform(-OFF_ALONG, OFF_ALONG),
                        rng.uniform(-OFF_SIDE, OFF_SIDE),
                        rng.uniform(*OFF_HEIGHT),
                    ]
                )
            )
            next_off = now + rng.uniform(0.6, 1.5)
        s.tilt_cmd += float(np.clip(goal_tilt - s.tilt_cmd, -TILT_RATE * control, TILT_RATE * control))
        off += np.clip(goal_off - off, -OFF_RATE * control, OFF_RATE * control)
        s.place = s.place0 + off
        s._command()
        for _ in range(steps):
            s.step()
        c = s.counts_now()
        if c["receiver"] >= s.max_balls or c["source"] == 0:
            break


def _in_front(m, d, cam: np.ndarray, p: np.ndarray, source: str) -> list[bool]:
    """Is a ball, and is an arm, on the line from the camera to the point? (Glass does not block.)"""
    import mujoco

    vec = p - cam
    dist = float(np.linalg.norm(vec))
    u = vec / dist
    start, travelled = cam.copy(), 0.0
    ball = arm = False
    gid = np.array([-1], dtype=np.int32)
    for _ in range(12):
        x = mujoco.mj_ray(m, d, start, u, None, 1, -1, gid)
        if x < 0 or travelled + x >= dist - 0.004:
            break
        name = m.body(m.geom_bodyid[gid[0]]).name
        if "ball" in name:
            ball = True
        elif name.startswith(("arm1", "arm2")):
            arm = True
            break
        travelled += x + 1e-4
        start = cam + u * travelled
    return [ball, arm]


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
    todo = [j for j in jobs if not (OUT / j["split"] / f"{j['name']}.json").exists()]
    print(f"{len(jobs)} pours, {len(todo)} to record, {args.workers} at a time", flush=True)
    t0 = time.time()
    # A fresh process for every pour: the renderers keep no state from one pour to the next.
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for k, meta in enumerate(pool.imap_unordered(_job, todo), 1):
            print(
                f"{k}/{len(todo)}  {time.time() - t0:5.0f} s  {meta['name']}  {meta.get('ended')}  "
                f"frames {meta.get('frames')}  {meta.get('wall_s')} s",
                flush=True,
            )
            if "trace" in meta:
                print(meta["trace"], flush=True)


if __name__ == "__main__":
    main()
