"""v3's whole job with the safety layer on: Step 6's ``run_seed``, unchanged, with its arm going through the
guard and, if asked, a person reaching in while it works.

v3's ``step-6-whole-run/run.py`` is loaded as it is. Three things are wrapped from outside, without changing a
v3 file: ``scene.build`` (``scene_plus.patched``: the scene gets the person, parked, and the safety camera),
``scene.step`` (``guard.install``) and ``test_scenes.build``, so the scene ``run_seed`` builds gets its guard
the moment it is made.

Step 0 (SAM 3 finding the tubes) moves nothing, so the guard has nothing to do there. Rather than run the 3.4
GB model again, its answer is taken as the bench's truth, which is what SAM 3 gave on all 20 seeds
(``step0_right`` in v3's results).

    --hand none        nobody comes: the run must leave v3's job alone
    --hand person      a person reaches in every 6 to 20 s (outside the zones, into the warning zone, into the
                       stop zone), with a new look each time; the lighting is drawn per job
    --detector perfect the zone from the simulation's truth (no pictures are rendered)
    --detector yolo    the trained detector of ``--version``, loaded through the signed model registry
    --limits loose     the normal layer's limits wide open (to measure what v3's jobs need)
    --no-scanner       no floor scanner, and the person's hand appears at the bench's edge with no walk-up
    --rule ssm         speed and separation monitoring (ssm.py; the default): stop or slow by the hand's gap
                       to the robot as it is now; --rule fixed: the fixed zones around the arm's base
    --max-hold 120     end a job held this long without a break (a false hold that never clears, so it can't
                       stall the batch; recorded as the job's error); 0: no limit
    --procedure FILE   the signed procedure record the run is made under (``results/procedure_vN.json``):
                       nothing starts if any script, the model or the settings changed since it was written

Which code made the run is kept with it (``provenance.py``): ``results/<run>/provenance.json`` (the git
commit, the SHA-256 of every script and safety file, the separation settings and the procedure record, if
any), and in short in every job's row (``provenance``: the git commit, the code fingerprint, the record's
name).

    cd v3-safety-demo
    pixi run python run_guarded.py --seeds 4 5 --workers 2 --hand person --detector yolo --version v2
    pixi run python run_guarded.py ... --procedure results/procedure_v2.json      # the final test
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "v3-centrifuge-loading"
STEPS = [
    "step-0-find",
    "step-1-weigh",
    "step-2-plan",
    "step-3-fill-balance-tube",
    "step-4-load-rotor",
    "step-5-close-and-report",
    "simulation-environment",
]
for p in [HERE, *(V3 / s for s in STEPS)]:
    if str(p) not in sys.path:
        sys.path.append(str(p))

OUT = HERE / "results"
MODELS = HERE / "models"
V3_RESULTS = V3 / "step-6-whole-run" / "results" / "whole_run.json"
# Fields that differ from run to run whatever happens (wall-clock times). Only v3's own fields are compared,
# so the ones added here (the guard's, the visits, the provenance) never count as a difference.
NOT_COMPARED = {"wall_seconds", "step0_seconds", "seed"}


def v3_whole_run():
    spec = importlib.util.spec_from_file_location("v3_whole_run", V3 / "step-6-whole-run" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def step0_from_truth(seed: int) -> dict:
    """Step 0's answer in run.py's form, from the bench as built (what SAM 3 found on every seed)."""
    from centrifuge_scene import scene
    from centrifuge_scene.settings import SAMPLE_COLOURS

    names = ("red", "yellow", "green", "purple", "orange")  # as run.find_tubes
    _, truth = scene.build(seed)
    cells = {}
    for name, (rack, cell) in truth.cells.items():
        if name in truth.samples:
            cells[f"{rack}/{cell}"] = {
                "kind": "sample",
                "colour": names[SAMPLE_COLOURS.index(truth.samples[name].colour)],
            }
        elif name.startswith("water"):
            cells[f"{rack}/{cell}"] = {"kind": "water", "colour": "blue"}
        else:
            cells[f"{rack}/{cell}"] = {"kind": "empty", "colour": "none"}
    return {"cells": cells, "seconds": 0.0, "right": True}


def job(args: tuple) -> dict:
    seed, hand_kind, limits_kind, name, detector_kind, version, rng_seed, rule, use_scanner, max_hold = args
    import numpy as np
    import test_scenes

    import detector as D
    import guard as G
    import keys
    import scene_plus
    import sensing
    import ssm
    from registry import Registry
    from safety_log import SafetyLog, read, verify

    run = v3_whole_run()
    limits = G.loose() if limits_kind == "loose" else G.Limits()
    key = keys.load()
    log_path = OUT / name / f"log_seed{seed:02d}.jsonl"
    log = SafetyLog(log_path, key=key)
    made: dict = {}
    plain_build = test_scenes.build
    rng = np.random.default_rng([rng_seed, seed])
    lighting = str(rng.choice(list(scene_plus.LIGHTING), p=[0.25, 0.5, 0.25]))
    light_scale = float(rng.uniform(*scene_plus.LIGHTING[lighting]))

    def build(seed_: int, changed: bool):
        model, data, truth = plain_build(seed_, changed)
        scene_plus.set_lighting(model, light_scale)
        person = sensing.Person(
            model,
            data,
            np.random.default_rng([rng_seed, seed, 1]),
            reaches=hand_kind == "person",
            rule=rule,
            walk_up=use_scanner,
        )
        camera = sensing.SafetyCamera(
            person, np.random.default_rng([rng_seed, seed, 2]), render=detector_kind == "yolo"
        )
        if detector_kind == "yolo":
            registry = Registry(MODELS / "registry.json", key=key)
            path = MODELS / registry.models[version]["file"]
            det = D.load(path, registry, log, sensing.yolo_builder(rule=rule))
            det = sensing.DisagreementRecorder(det, OUT / name / f"disagreements_seed{seed:02d}")
        else:
            det = sensing.perfect_detector(rule)
        scanner = sensing.FloorScanner(person) if use_scanner else None
        guard = G.Guard(
            model, data, camera, det, log, limits=limits, trace=True, scanner=scanner, max_hold=max_hold
        )
        guard.before_physics.append(person.before_physics)
        person.speed = guard.speed_setting
        made.update(person=person, camera=camera, guard=G.attach(guard))
        return model, data, truth

    t0 = time.time()
    test_scenes.build = build
    G.install()
    try:
        with scene_plus.patched():
            out = run.run_seed((seed, step0_from_truth(seed)))
    except G.SafetyStop as e:
        out = {"seed": seed, "error": f"SafetyStop: {e}", "success": False}
        made["guard"].hold(1.0)
    except Exception as e:  # noqa: BLE001 - recorded, so one bad seed does not end the batch
        out = {
            "seed": seed,
            "error": f"{type(e).__name__}: {e}",
            "success": False,
            "trace": traceback.format_exc(),
        }
    finally:
        test_scenes.build = plain_build
        G.uninstall()
        log.close()
    g = made.get("guard")
    out["wall_seconds"] = round(time.time() - t0, 1)
    out["lighting"] = {"level": lighting, "scale": round(light_scale, 3)}
    out["detector"] = g.version if g is not None else None
    out["rule"] = rule
    out["floor_scanner"] = use_scanner
    if rule == "ssm":
        out["ssm"] = ssm.settings()
    if g is not None:
        out["guard"] = g.summary()
        person = made["person"]
        person.finish(float(g.data.time))
        out["visits"] = [v.summary() for v in person.visits]
        made["camera"].close()
        if isinstance(g.detector, sensing.DisagreementRecorder):
            out["disagreements"] = {"frames": g.detector.disagreements, "saved": g.detector.saved}
        entries = read(log_path)
        out["guard"]["log_problems"] = verify(entries, head=g.log.head, key=key)
        out["guard"]["replay_disagrees"] = G.replay(entries)[:5]
        (OUT / name / f"trace_seed{seed:02d}.json").write_text(json.dumps(g.trace))
    return out


def compare(row: dict, v3_rows: dict[int, dict]) -> list[str]:
    """Where a guarded run's result differs from v3's own run of the same seed."""
    ref = v3_rows.get(row["seed"])
    if ref is None:
        return ["no v3 result for this seed"]
    row = json.loads(json.dumps(row, default=str))  # as v3's row went through JSON (dict keys become text)
    diffs = []
    for k, v in ref.items():
        if k in NOT_COMPARED:
            continue
        if row.get(k) != v:
            diffs.append(f"{k}: v3 {v!r}, guarded {row.get(k)!r}")
    return diffs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--hand", choices=("none", "person"), default="none")
    p.add_argument("--detector", choices=("perfect", "yolo"), default="perfect")
    p.add_argument("--version", default=None, help="the registry's model version (default: the active one)")
    p.add_argument("--limits", choices=("set", "loose"), default="set")
    p.add_argument("--rng", type=int, default=0, help="the person's and the lighting's random numbers")
    p.add_argument("--rule", choices=("ssm", "fixed"), default="ssm")
    p.add_argument(
        "--scanner",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the floor scanner in front of the bench, and the person walking up through it (default: on)",
    )
    p.add_argument(
        "--max-hold",
        type=float,
        default=120.0,
        help="end a job held this many seconds without a break (a hold that never clears); 0: no limit",
    )
    p.add_argument("--name", default=None)
    p.add_argument(
        "--procedure",
        default=None,
        metavar="RECORD",
        help="the signed procedure record to run under (results/procedure_vN.json): refuse to start if the "
        "code, the model or the settings changed since it was written",
    )
    a = p.parse_args()
    import provenance

    if a.procedure:
        provenance.require(a.procedure)
    version = a.version
    if a.detector == "yolo" and version is None:
        import keys
        from registry import Registry

        version = Registry(MODELS / "registry.json", key=keys.load()).active
    name = a.name or f"guarded_{a.hand}_{version or a.detector}"
    (OUT / name).mkdir(parents=True, exist_ok=True)
    made_with = provenance.provenance(a.procedure)
    (OUT / name / "provenance.json").write_text(json.dumps(made_with, indent=1) + "\n")
    short = {
        "git commit": made_with["git commit"],
        "code fingerprint": made_with["code fingerprint (sha256 over the file list below)"],
        "procedure record name": made_with.get("procedure record", {}).get("name"),
    }
    v3_rows = {r["seed"]: r for r in json.loads(V3_RESULTS.read_text())}
    rows = []
    max_hold = a.max_hold or None
    work = [
        (s, a.hand, a.limits, name, a.detector, version, a.rng, a.rule, a.scanner, max_hold) for s in a.seeds
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        # Each job is reported, and the results file rewritten, as soon as it finishes.
        for future in as_completed([pool.submit(job, w) for w in work]):
            r = future.result()
            r["provenance"] = short
            if a.hand == "none":
                r["same_as_v3"] = compare(r, v3_rows)
            rows.append(r)
            g = r.get("guard", {})
            visits = r.get("visits", [])
            touch = sum(v["contact_moving"] > 0 for v in visits)
            stop_s = [x["seconds"] for x in g.get("stops", []) if x.get("seconds") is not None]
            ok = r.get("success") or (r.get("all_samples_loaded") and r.get("balanced"))
            same = ""
            if a.hand == "none":
                same = "same as v3" if not r["same_as_v3"] else f"DIFFERS {r['same_as_v3'][:2]}"
            print(
                f"{'ok ' if ok else 'BAD'} seed {r['seed']:2d} {r.get('scenario', ''):8s} "
                f"reaches {len(visits)} touched-while-moving {touch} "
                f"held {g.get('held_seconds')} s slow {g.get('slow_seconds')} s "
                f"longest stop {max(stop_s, default=0):.3f} s "
                f"log ok {not g.get('log_problems')} replay ok {not g.get('replay_disagrees')} "
                f"{same} {r.get('error', '')} {r['wall_seconds']:.0f} s",
                flush=True,
            )
            rows.sort(key=lambda row: row["seed"])
            (OUT / name / "results.json").write_text(json.dumps(rows, indent=1, default=str))
    if a.hand == "none":
        same = sum(not r["same_as_v3"] for r in rows)
        print(f"\nsame as v3's own results: {same} of {len(rows)}")
    done = sum(bool(r.get("all_samples_loaded") and r.get("balanced") and not r.get("error")) for r in rows)
    print(f"loaded and balanced: {done} of {len(rows)}")


if __name__ == "__main__":
    main()
