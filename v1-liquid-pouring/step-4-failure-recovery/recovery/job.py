"""The whole job on one scene, from the start: nothing saved in between.

    Step 0       the overhead camera and Step 0's detector find the racks and tubes
    Step 1b      both arms pick and carry their tubes to the pouring point (Step 1's grasp network on the
                 wrist camera), with the pick check on (pick.watch): a tube not in the fingers stops the job
                 there (R27)
    the pour     the recovery session (recovery.session), exactly as recovery.run runs it: the pour with its
                 watchers, the boss, the put back, and with --watchers phase2 the put-back check (R28)

recovery.run starts the pour from a saved Step 1b run (step-2-pour/data/starts, made by pour.start). This
does the same in memory: Step 1b runs in the same scene pour.start uses (without the recovery parts: the
tray, the waste beaker, the check rack and their cameras), and its end is handed to the session in the
scene with those parts, as recovery.scene.load does with a saved one. The parts are fixed to the table, so
the simulation's state fits both. Nothing in Step 1b, the pour or the put back is changed; recovery.run
and its saved starts work as before.

A case is a failure case of recovery.run (recovery.faults.CASES), "normal", or "pick-drop": the source made
to drop back into its rack after rising 2 cm in the lift (pick.watch.Dropping), to show R27.

    python -m recovery.job --seeds 151 153 --cases normal --workers 4 --film
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

# The simulation and Step 0's detector before PyTorch (as recovery.run): the other way round, two copies
# of the OpenMP library load and the process stops.
from . import session  # noqa: F401
from .faults import CASES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "job"
PICK_DROP = ("arm1", 20.0)  # "pick-drop": Arm B's source drops back after rising 20 mm
PICK_FILM_EVERY = 2  # the pick is long and slow: every second picture (shown twice as fast)


def pick(seed: int, size: float, drop=None, film_path: Path | None = None, title: str = ""):
    """Step 1b with the pick check, in the plain scene. Returns (state, meta, report); state is None when
    the pick and carry did not end with both tubes at the pouring point."""
    import mujoco
    import numpy as np
    from carry import episode
    from carry.perceive import Perception
    from lab_scene import scene as lab
    from pour.start import STATE, held_tubes

    from pick.check import opening
    from pick.watch import Dropping

    from . import scene

    model, truth = lab.build(seed)
    data = mujoco.MjData(model)
    episode.prepare(model, data)
    co = Dropping(model, data, Perception(), episode.load_net(), drop=drop)
    co.containers = truth.containers

    film = None
    if film_path is not None:
        from .film import Film

        # Filmed in the scene with the recovery parts, so the video looks the same all through.
        fm, _ = scene.build(seed)
        fd = mujoco.MjData(fm)
        assert fm.nq == model.nq
        film = Film(fm, film_path, title)
        # Wider than the pour's view, so both arms and all the racks stay in sight while they pick and carry.
        film.camera.lookat[:] = (0.45, 0.0, 0.12)
        film.camera.distance = 1.55
        film.camera.azimuth = 120.0
        film.camera.elevation = -32.0
        every = max(1, round(1 / 15 / model.opt.timestep)) * PICK_FILM_EVERY
        steps = [0]

        def picture(alert: str = "") -> None:
            fd.qpos[:] = data.qpos
            mujoco.mj_kinematics(fm, fd)
            gaps = {a: opening(model, data, a) * 1000 for a in (episode.SOURCE_ARM, episode.RECEIVER_ARM)}
            status = (
                f"t={data.time:.0f}s  pick and carry (2x)  |  fingers: Arm B "
                f"{gaps[episode.SOURCE_ARM]:.1f} mm, Arm A {gaps[episode.RECEIVER_ARM]:.1f} mm"
            )
            arm_name = {episode.SOURCE_ARM: "Arm B", episode.RECEIVER_ARM: "Arm A"}
            lines = [f"{t:5.1f}s  {arm_name.get(a, a)}: {m}" for t, a, m in co.log]
            film.frame(fd, None, status, lines, alert)

        def every_step() -> None:
            steps[0] += 1
            if steps[0] % every == 0:
                picture()

        co.on_step = every_step

    sizes = [size] + [s for s in (0.2, 0.15, 0.1) if s != size]
    start = time.time()
    result = co.run(sizes)
    meta = {
        "seed": seed,
        "asked": size,
        "size": result.get("size"),
        "done": bool(result.get("done")),
        "failure": result.get("failure"),
        "gripped_below_rim_cm": result.get("gripped_below_rim_cm"),
        "meet_distance_mm": result.get("meet_distance_mm"),
        "wall_seconds": round(time.time() - start, 1),
    }
    report = {
        **meta,
        "pick_check": {
            a: {
                "opening_at_close_mm": round(f.at_close * 1000, 2) if f.at_close else None,
                "alarm": f.alarm_at is not None,
            }
            for a, f in co.feel.items()
        },
        "drop": list(drop) if drop else None,
        "log": co.log,
    }
    if film is not None:
        failure = result.get("failure") or ""
        if failure.startswith("R27"):
            who = "Arm B" if "arm1" in failure.split(":")[1] else "Arm A"
            alert = f"R27: {who}'s fingers closed all the way: no tube in them. Stop, call a person"
        else:
            alert = f"stopped: {failure[:70]}" if failure else ""
        for _ in range(30 if failure else 1):  # hold the last picture 2 s when the job stops here
            picture(alert)
        film.close()
    if not meta["done"]:
        return None, meta, report
    meta["receiver"], meta["source"] = held_tubes(model, data, truth.containers)
    state = np.zeros(mujoco.mj_stateSize(model, STATE))
    mujoco.mj_getState(model, data, state, STATE)
    return state, meta, report


def run_job(
    seed: int,
    size: float,
    case: str,
    watchers: str = "phase2",
    recover: bool = True,
    film: Path | None = None,
    out: Path | None = None,
) -> dict:
    import mujoco

    from .jobsheet import JobSheet
    from .scene import STATE, build
    from .session import Session

    name = f"job_seed{seed}_size{int(size * 1000)}"
    title = f"{case}  |  seed {seed}, whole job  |  recovery {'on' if recover else 'off'}"
    pick_film = film.with_name(film.stem + "__pick.mp4") if film else None
    pour_film = film.with_name(film.stem + "__pour.mp4") if film else None
    drop = PICK_DROP if case == "pick-drop" else None
    state, meta, report = pick(seed, size, drop=drop, film_path=pick_film, title=title)
    if state is None:
        failure = meta["failure"] or "the pick and carry did not finish"
        result = {"start": name, "case": case, "recover": recover, "watchers": watchers, "pick": report}
        result["outcome"] = f"stopped at the pick: {failure}"
        result["rules"] = ["R27"] if failure.startswith("R27") else []
        if film:
            pick_film.rename(film)
    else:

        def load(_path):
            model, truth = build(seed)
            data = mujoco.MjData(model)
            mujoco.mj_setState(model, data, state, STATE)
            mujoco.mj_forward(model, data)
            return model, data, truth.containers, meta

        fault, target = CASES[case] if case not in ("normal", "pick-drop") else (None, 50.0)
        s = Session(
            Path(name),
            JobSheet(target_pct=target),
            fault,
            recover=recover,
            film=pour_film,
            title=title,
            watchers=watchers,
            load=load,
        )
        result = s.run()
        result["case"] = case
        result["pick"] = report
        if film:
            _join([pick_film, pour_film], film)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{case}__{name}__{'on' if recover else 'off'}.json").write_text(
            json.dumps(result, indent=1, default=str)
        )
    return result


def _join(parts: list[Path], into: Path) -> None:
    """One video from the pick's and the pour's (same size and settings, so no re-encoding)."""
    listing = into.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
    subprocess.run([*cmd, "-c", "copy", str(into)], check=True)
    listing.unlink()
    for p in parts:
        p.unlink()


def _job(args) -> dict:
    import torch

    torch.set_num_threads(1)
    seed, size, case, recover, watchers, film, out = args
    try:
        return run_job(seed, size, case, watchers=watchers, recover=recover, film=film, out=out)
    except Exception as e:  # one broken run must not stop the others
        import traceback

        return {
            "case": case,
            "start": f"job_seed{seed}",
            "outcome": f"crashed: {e!r}",
            "trace": traceback.format_exc(),
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[151, 153, 154, 158])
    p.add_argument("--size", type=float, default=0.15, help="the tube size asked for first, m")
    p.add_argument("--cases", nargs="+", default=["normal"], choices=["normal", "pick-drop", *CASES])
    p.add_argument("--modes", nargs="+", default=["on"], choices=["on", "off"])
    p.add_argument("--watchers", default="phase2", choices=["truth", "phase2", "phase2-truelip"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--film", action="store_true", help="a video of every run, into --out/videos")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    jobs = [
        (
            seed,
            a.size,
            case,
            mode == "on",
            a.watchers,
            a.out / "videos" / f"{case}__seed{seed}.mp4" if a.film else None,
            a.out,
        )
        for case in a.cases
        for seed in a.seeds
        for mode in a.modes
    ]
    t0 = time.time()
    print(f"{len(jobs)} runs, {a.workers} at a time", flush=True)
    # One fresh process per run, as recovery.run.
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, jobs):
            line = {k: r.get(k) for k in ("case", "start", "outcome", "level_pct", "rules")}
            line["pick"] = (r.get("pick") or {}).get("failure") or "ok"
            line["spilled"] = (r.get("balls") or {}).get("spilled")
            check = (r.get("put_back") or {}).get("check") if isinstance(r.get("put_back"), dict) else None
            line["put_back_check"] = None if check is None else check.get("ok")
            print(f"{time.time() - t0:5.0f} s {json.dumps(line, default=str)}", flush=True)


if __name__ == "__main__":
    main()
