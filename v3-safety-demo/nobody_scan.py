"""
False alarms with nobody there: the detector over every recorded moment of real v3 jobs, with the cell empty.


The closed-loop run found what the picture test had missed: in one pose, the robot's own gripper (dark fingers
around a tube) looked like a dark glove to YOLO v2. The arm held, the scene stood still, the detector kept
seeing the same "hand", and the job never finished (docs/details/integration.md). Every moment the robot can
be in must be checked with nobody there.

For each recorded job snapshot (``record_jobs.py``, every ``--every``-th one), with a random lighting level
and the camera's sensor noise, it runs a registry version of the detector and the fixed rule, and counts the
pictures where the zone is not clear. Two uses:

- **a test** (seeds 4 to 7, never trained on; ``--sealed`` for the sealed jobs of the final test, test plan
  P2-6): the false-alarm rate with nobody there, with a 95% upper bound, the same per job, a job-cluster
  bootstrap (frames of one job are not independent, test plan section 4.2), and the longest run of
  consecutive alarm snapshots (a long run is a pose that could hold the arm for good, like the v2 gripper);
- **mining** (seeds 0 to 3, the training jobs, ``--save``): every picture where the model sees even a weak
  "hand" (any box at ``--mine-conf`` or above, far below the release threshold, so near-misses count too) is
  written out as a training picture with no hand in it (and its depth), for the next version to learn from.
  ``--lightings 2`` renders each moment under two lighting levels. Mining uses the approved model's bytes
  with a lower threshold; it never feeds the safety function.

Jobs run in parallel (``--workers``, one job per task). Each job draws its lighting and sensor noise from its
own random numbers, ``default_rng([rng, seed])``, so the pictures do not depend on the number of workers or
the order jobs finish in. (Scans made before 4 Dec drew all jobs from one ``default_rng(rng)``, so their
pictures differ from today's; the rates are comparable, the pictures are not.)

``--also`` runs more registry versions on the very same pictures (same render, same noise), each into its own
result file ``nobody_<name>__<version>.json``: rendering is the slow part, so comparing two versions for the
update test (release rule 5) costs one render, not two.

    python nobody_scan.py --version v2 --jobs 4 5 6 7 --name test_v2
    python nobody_scan.py --version v5 --also v4 --jobs 4 5 6 7 --workers 4 --name test_v5
    python nobody_scan.py --version v5 --also v4 --sealed --workers 4 --procedure results/procedure_v6.json \
        --name sealed_v5                    # the final test: only under a signed procedure record
    python nobody_scan.py --version v3 --weights runs/v3/weights/best.pt --threshold 0.1 \
        --jobs 4 5 6 7 --name test_v3       # a candidate, before it is approved
    python nobody_scan.py --version v2 --jobs 0 1 2 3 --every 1 --lightings 2 --mine-conf 0.01 \
        --save train_negatives --name mine_v2
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import dataset
import detector as D
import hand
import keys
import provenance
import scene_plus
import sensing
from evaluate import upper_bound
from registry import Registry
from safety_log import SafetyLog

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODELS = HERE / "models"
INDEX = HERE / "manifests" / "index.json"
SEALED_MANIFEST = HERE / "manifests" / "sealed" / "sealed.json"  # where data_manifest.py --sealed writes it
EXAMPLES_PER_JOB = 10  # pictures of alarms saved per job and version
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 2026  # fixed, and written into the results, so the bootstrap can be repeated exactly
RUN_KEY = "longest run of consecutive alarm snapshots"
BOOT_KEY = "upper95 (95th percentile of the resampled rates)"

_DETECTORS: dict = {}  # per worker process: detectors already built, so each is set up once, not once a job


def sealed_seeds() -> list[int]:
    """The sealed split's job seeds, from its manifest only (never from data/sealed).

    Looked up in ``manifests/index.json`` first; the sealed set's own manifest
    (``manifests/sealed/sealed.json``) is used if the index does not list it.
    """
    split = json.loads(INDEX.read_text()).get("splits", {}).get("sealed")
    if split is None and SEALED_MANIFEST.exists():
        split = json.loads(SEALED_MANIFEST.read_text())
    seeds = sorted({int(s) for s in (split or {}).get("job seeds", [])})
    if not seeds:
        raise SystemExit(f"no sealed job seeds listed in {INDEX.name} or {SEALED_MANIFEST.relative_to(HERE)}")
    return seeds


def build(version: str, weights: str | None, threshold: float | None, mine_conf: float | None):
    """The detector (and the miner, when mining) for one version, made the same way in every worker."""
    spec = (version, weights, threshold, mine_conf)
    if spec in _DETECTORS:
        return _DETECTORS[spec]
    miner = None
    if weights:
        # A candidate under test: not in the registry yet (it enters only after passing the update test).
        # Never used by the safety function; the closed-loop runs load models only through the registry.
        blob = Path(weights).read_bytes()
        det = sensing.YoloDetector(blob, version, {"threshold": threshold, "imgsz": 640})
    else:
        registry = Registry(MODELS / "registry.json", key=keys.load())
        det = D.load(MODELS / registry.models[version]["file"], registry, SafetyLog(), sensing.yolo_builder())
        if mine_conf is not None:
            blob, entry = registry.read_approved(MODELS / registry.models[version]["file"])
            miner = sensing.YoloDetector(blob, version, {**entry["settings"], "threshold": mine_conf})
    _DETECTORS[spec] = (det, miner)
    return det, miner


def scan_job(task: dict) -> dict:
    """One job: every ``every``-th snapshot, each version's detection of the same picture.

    Returns the rows per version, in snapshot order.
    """
    seed, versions, save, lightings = task["seed"], task["versions"], task["save"], task["lightings"]
    dets = {}
    miner = None
    for v in versions:
        mine = task["mine_conf"] if (save and v == versions[0]) else None
        dets[v], m = build(v, task["weights"] if v == versions[0] else None, task["threshold"], mine)
        miner = miner or m
    rng = np.random.default_rng([task["rng"], seed])
    model, _ = scene_plus.build(seed, awake=True)
    data = mujoco.MjData(model)
    job = dataset.load_job(seed)
    person = sensing.Person(model, data, rng, reaches=False)
    cam = sensing.SafetyCamera(person, rng)
    rows: dict[str, list[dict]] = {v: [] for v in versions}
    shown = dict.fromkeys(versions, 0)
    count = 0
    for i in range(0, len(job["time"]), task["every"]):
        for _ in range(lightings):
            count += 1
            dataset.set_snapshot(model, data, job, i)
            level = str(rng.choice(list(scene_plus.LIGHTING), p=[0.25, 0.5, 0.25]))
            scene_plus.set_lighting(model, float(rng.uniform(*scene_plus.LIGHTING[level])))
            hand.place(model, data, None, np.array([1.0, 0, 0, 0]))
            mujoco.mj_forward(model, data)
            frame = cam.capture(model, data, count)
            found_any = False
            for v, det in dets.items():
                d = det.detect(frame)
                row = {
                    "seed": seed,
                    "snapshot": i,
                    "t": float(job["time"][i]),
                    "lighting": level,
                    "zone": d.zone,
                    "score": round(d.score, 3),
                    "boxes": [[round(x, 1) for x in b] for b in d.boxes],
                }
                rows[v].append(row)
                if v == versions[0]:
                    found_any = bool(d.boxes) or d.zone != "clear"
                if d.zone != "clear" and shown[v] < EXAMPLES_PER_JOB:
                    shown[v] += 1
                    im = Image.fromarray(frame.image)
                    draw = ImageDraw.Draw(im)
                    for b in d.boxes:
                        draw.rectangle(b, outline=(255, 0, 255), width=2)
                    im.save(Path(task["examples"][v]) / f"seed{seed}_snap{i:05d}_{d.zone}.jpg", quality=90)
            weak = bool(miner.detect(frame).boxes) if miner is not None else False
            if save and (found_any or weak):
                # A picture with no hand in it that the detector got wrong, or nearly: a training picture with
                # no box. The stem holds the job's seed and the job's own picture counter, so it is unique
                # whatever the number of workers.
                stem = f"{save}_s{seed}_{count:05d}"
                Image.fromarray(frame.image).save(dataset.OUT / "images" / save / f"{stem}.jpg", quality=92)
                (dataset.OUT / "labels" / save / f"{stem}.txt").write_text("")
                dataset.save_depth(dataset.OUT / "depth" / save / f"{stem}.png", frame.depth)
    cam.close()
    return {"seed": seed, "rows": rows}


def longest_run(rows: list[dict]) -> int:
    """The most consecutive scanned snapshots of one job that all raised an alarm.

    A snapshot counts as an alarm if any of its pictures (one per lighting level) is not clear; snapshots are
    ``every`` x 0.25 s apart.
    """
    alarm_at: dict[int, bool] = {}
    for r in rows:
        alarm_at[r["snapshot"]] = alarm_at.get(r["snapshot"], False) or r["zone"] != "clear"
    best = run = 0
    for i in sorted(alarm_at):
        run = run + 1 if alarm_at[i] else 0
        best = max(best, run)
    return best


def job_bootstrap(per_job: dict[str, dict]) -> dict:
    """The false-alarm rate with whole jobs resampled (with replacement), since frames of one job are not
    independent (test plan section 4.2)."""
    n = np.array([j["pictures"] for j in per_job.values()], dtype=float)
    k = np.array([j["false alarms"] for j in per_job.values()], dtype=float)
    out = {"jobs": len(n), "resamples": BOOTSTRAP_RESAMPLES, "rng seed": BOOTSTRAP_SEED}
    if not len(n) or n.sum() == 0:
        return {**out, "rate": None, BOOT_KEY: None}
    pick = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(n), size=(BOOTSTRAP_RESAMPLES, len(n)))
    rates = k[pick].sum(axis=1) / np.maximum(n[pick].sum(axis=1), 1)
    return {
        **out,
        "rate": float(k.sum() / n.sum()),
        BOOT_KEY: float(np.percentile(rates, 95)),
    }


def summarise(version: str, jobs: list[int], rows: list[dict], settings: dict) -> dict:
    alarms = [r for r in rows if r["zone"] != "clear"]
    n, k = len(rows), len(alarms)
    per_job = {}
    for s in jobs:
        mine = [r for r in rows if r["seed"] == s]
        per_job[str(s)] = {
            "pictures": len(mine),
            "false alarms": sum(r["zone"] != "clear" for r in mine),
            RUN_KEY: longest_run(mine),
        }
    return {
        "version": version,
        "jobs": jobs,
        **settings,
        "pictures": n,
        "pictures with a box": sum(bool(r["boxes"]) for r in rows),
        "false alarms (zone not clear)": {
            "k": k,
            "n": n,
            "rate": k / n if n else None,
            "upper95": upper_bound(k, n),
        },
        "job-cluster bootstrap (resampling jobs)": job_bootstrap(per_job),
        RUN_KEY: max((j[RUN_KEY] for j in per_job.values()), default=0),
        "by job": {s: j["false alarms"] for s, j in per_job.items()},
        "by job (pictures, false alarms)": per_job,
        "alarms": alarms,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--version", required=True)
    p.add_argument("--also", nargs="+", default=[], help="more registry versions, run on the same pictures")
    p.add_argument("--jobs", type=int, nargs="+", default=None)
    p.add_argument("--sealed", action="store_true", help="the sealed split's job seeds (final test only)")
    p.add_argument("--every", type=int, default=2, help="use every n-th snapshot (they are 0.25 s apart)")
    p.add_argument("--rng", type=int, default=7)
    p.add_argument("--workers", type=int, default=1, help="jobs rendered at once (one process each)")
    p.add_argument("--save", default=None, help="write the false alarms as hand-free training pictures here")
    p.add_argument("--lightings", type=int, default=1, help="lighting levels drawn per moment")
    p.add_argument(
        "--mine-conf", type=float, default=None, help="when saving: also keep near-misses this sure"
    )
    p.add_argument("--weights", default=None, help="a candidate's weights, not yet in the registry")
    p.add_argument("--threshold", type=float, default=None, help="with --weights: the chosen threshold")
    p.add_argument("--procedure", default=None, help="the signed procedure record this run must match")
    p.add_argument("--name", required=True)
    a = p.parse_args()
    if a.procedure:
        provenance.require(a.procedure)  # refuses to start if the code changed since the record
    if a.sealed == (a.jobs is not None):
        p.error("give exactly one of --jobs and --sealed")
    if a.also and (a.weights or a.save):
        p.error("--also is not allowed with --weights or --save")
    if a.weights and a.threshold is None:
        p.error("a candidate needs the --threshold chosen on validation (evaluate.py)")
    if a.weights and a.save and a.mine_conf is not None:
        p.error("mine with an approved version, not a candidate")
    versions = [a.version] + [v for v in dict.fromkeys(a.also) if v != a.version]
    jobs = sealed_seeds() if a.sealed else sorted(set(a.jobs))
    started = time.perf_counter()
    prov = provenance.provenance(a.procedure)

    examples = {
        v: RESULTS / (f"nobody_{a.name}" if v == a.version else f"nobody_{a.name}__{v}") for v in versions
    }
    for folder in examples.values():
        folder.mkdir(parents=True, exist_ok=True)
    if a.save:
        for sub in ("images", "labels", "depth"):
            (dataset.OUT / sub / a.save).mkdir(parents=True, exist_ok=True)
    tasks = [
        {
            "seed": s,
            "versions": versions,
            "every": a.every,
            "rng": a.rng,
            "lightings": a.lightings,
            "save": a.save,
            "mine_conf": a.mine_conf,
            "weights": a.weights,
            "threshold": a.threshold,
            "examples": {v: str(f) for v, f in examples.items()},
        }
        for s in jobs
    ]
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        done = {r["seed"]: r for r in pool.map(scan_job, tasks)}
    elapsed = time.perf_counter() - started

    settings = {
        "jobs from": "sealed split manifest" if a.sealed else "--jobs",
        "every": a.every,
        "lightings": a.lightings,
        "rng": {"seed": a.rng, "per job": "numpy default_rng([seed, job seed])"},
        "workers": a.workers,
        "rendered with": versions,
        "wall time (s)": round(elapsed, 1),
    }
    pictures = sum(len(done[s]["rows"][a.version]) for s in jobs)
    for v in versions:
        rows = [r for s in jobs for r in done[s]["rows"][v]]  # in job-seed order
        r = summarise(v, jobs, rows, settings)
        r["provenance"] = prov
        out = RESULTS / (f"nobody_{a.name}.json" if v == a.version else f"nobody_{a.name}__{v}.json")
        out.write_text(json.dumps(r, indent=1) + "\n")
        f = r["false alarms (zone not clear)"]
        b = r["job-cluster bootstrap (resampling jobs)"]
        print(
            f"{v} on jobs {jobs}: {f['k']} false alarms in {f['n']} pictures with nobody there "
            f"({f['rate']:.2%}, 95% upper bound {f['upper95']:.2%}, job bootstrap 95th percentile "
            f"{b[BOOT_KEY]:.2%}); {r['pictures with a box']} with a "
            f"box; longest alarm run {r[RUN_KEY]}; by job {r['by job']} -> {out.relative_to(HERE)}"
        )
    print(
        f"{pictures} pictures rendered in {elapsed:.0f} s ({pictures / elapsed:.2f} pictures/s, "
        f"{a.workers} workers, each picture through {len(versions)} version(s))"
    )


if __name__ == "__main__":
    main()
