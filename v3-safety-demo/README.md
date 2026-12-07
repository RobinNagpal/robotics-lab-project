# v3 Safety Demo: an ML Safety Function, Tested

A camera on the ceiling watches v3's lab bench. When a person's hand comes too close to the moving robot, an
ML model (YOLO) spots it and the arm slows down or stops. Then we test it the way a notified body would ask
us to. It is a sample of the ML safety testing DoDAO offers notified bodies. Everything runs in v3's MuJoCo
simulation, and v3 itself is not changed.

![A person reaching in while the robot works](docs/2-solution/images/scene-person.jpg)

## Status (7 Dec 2026)

**Built, and tested the way a notified body would ask.** On a sealed test set the detector misses at most 0.75%
of hands close to the robot and gave no false alarm in 7,272 empty-bench pictures; with a person reaching in
during real jobs, 3 of 295 counted reaches got a late stop (no touch), so that test fails and is declared as a
limit. 450 of 450 injected faults were handled safely. The technical file was reviewed as an inspector would, and
a sample test report written. Only the short video is left. Details:
[docs/0-where-we-are.md](docs/0-where-we-are.md).

## Where to read (in this order)

| # | Page | What it covers |
|---|---|---|
| 0 | [Where we are](docs/0-where-we-are.md) | **start here**: what is done and what is not |
| 1 | [Problem statement](docs/1-problem-statement.md) | the problem, why we built this, what counts as success, the words used |
| 2.0 | [How it works: overview](docs/2-solution/2.0-overview.md) | the whole system at a glance (diagram), the main ideas, how we built it |
| 2.1 | [Simulation environment](docs/2-solution/2.1-simulation-environment.md) | the person, the camera, the floor scanner we added to v3's scene |
| 2.2 | [Safety camera](docs/2-solution/2.2-safety-camera.md) | which camera, where, and why it needs depth |
| 2.3 | [Hand detector](docs/2-solution/2.3-hand-detector.md) | the ML part: YOLO, its pictures, versions v1 to v5, what it gets wrong |
| 2.4 | [Safety layer](docs/2-solution/2.4-safety-layer.md) | slowing and stopping the arm without changing v3; watchdog, limits, log, registry |
| 2.5 | [Stop distance and floor scanner](docs/2-solution/2.5-separation-and-floor-scanner.md) | how close a hand may come, the gentle stop, the floor scanner |
| 2.6 | [Whole system runs](docs/2-solution/2.6-whole-system-runs.md) | everything together in real jobs, and what that found |
| 3.0 | [Testing overview](docs/3-testing/3.0-testing-overview.md) | the tests for a notified body in plain words: the law, the three packages, where they stand |
| 3.1 | [Test plan](docs/3-testing/3.1-test-plan.md) | the full plan: every test, clause, number and source |
| 3.2 | [Phase 1 results](docs/3-testing/3.2-phase-1-results.md) | the ML tests on the sealed test set |
| 3.3 | [Package 3 results](docs/3-testing/3.3-package-3-results.md) | the "break it on purpose" tests: faults and emergency stops in real jobs |
| 3.4 | [Package 1 review](docs/3-testing/3.4-package-1-review.md) | the technical file read as an inspector would: scope and gaps |
| 3.5 | [Sample test report](docs/3-testing/3.5-sample-test-report.md) | the report a testing lab would write, with our results |

The full working notes behind each page are in [docs/details/](docs/details/README.md).

## What is here

The person, the camera and the detector (Track A):

| File | What it does |
|---|---|
| `scene_plus.py` | v3's scene with the person, the safety camera and a floor added (v3's physics and cameras unchanged); `patched()` makes v3's own step code use it |
| `hand.py` | the person's arm and hand (simple shapes), their look (size, colours), and random reaches |
| `zones.py` | the stop and warning zones, the truth for each frame, and the gap between the person and the robot |
| `cameras.py` | the RGB-D safety camera, and turning world points into pixels and back |
| `render.py` | pictures with their truth; the go / no-go contact sheet |
| `record_jobs.py` | records real v3 jobs (the scene every 0.25 s) to draw the person into |
| `dataset.py` | the detector's pictures, YOLO labels, depth pictures and truth |
| `train_yolo.py` | trains the YOLO11n hand detector on the Mac's GPU |
| `box_zone.py` | hand box + depth -> the hand's points in space; the fixed zones' rule (kept for the picture tests) |
| `evaluate.py` | missed hands and false alarms on the test pictures, per condition |
| `nobody_scan.py` | false alarms with nobody there over recorded jobs; mining them as training pictures |
| `release_check.py` | the update test: may a new detector version replace the current one |
| `data_manifest.py` | a SHA-256 fingerprint for every training, validation and test picture (`manifests/`); `--check` verifies the data |
| `freeze_procedure.py` | freezes the test procedure (scripts, settings, model, data, pass criteria) in a signed record; `--check` shows any change |
| `compare_runs.py` | the closed-loop runs side by side: contacts, gaps, stop times, time held and slowed |
| `doc_figures.py` | the pictures in the overview docs (`docs/2-solution/images/`) |
| `demo_video.py` | a short video of one job: a person reaches in, the arm slows, holds and carries on |

The safety layer (Track B):

| File | What it does |
|---|---|
| `guard.py` | the wrapper around v3's `scene.step`: slow, controlled stop, the behaviour rules, the watchdog, the normal layer (with the reduced-speed check), the floor scanner's input |
| `ssm.py` | speed and separation monitoring: the robot's outline, the protective distances, the decision |
| `detector.py` | the detector interface, the perfect detector, and `load` (through the registry only) |
| `safety_log.py` | the hash-chained, keyed safety log |
| `registry.py` | approved models with their settings, signed; activate, revoke, rollback |
| `keys.py` | the secret key that signs the log and the registry (made on first use, never committed) |
| `standin.py` | phase 1 stand-ins, now used only by the unit tests |

Joined (phase 3):

| File | What it does |
|---|---|
| `sensing.py` | the person during a job (with the walk-up), the floor scanner, the RGB-D camera with sensor noise, the YOLO and perfect detectors (either rule), contact measuring |
| `run_guarded.py` | v3's whole job with the guard on, and a person reaching in if asked |
| `models/registry.json` | the signed registry: v1, v2, v4 and v5, v5 active (the model files themselves are not committed) |
| `tests/` | 132 tests: v3's scene, physics and cameras unchanged; zones, hand, reaches; guard, watchdog, normal layer; log, registry, signing; the joined parts; separation distances, the robot's outline, the controlled stop, the floor scanner |

## How to run

The demo has its own environment (`pixi.toml`: v3's simulation packages plus YOLO); it sets `PYTHONPATH` to this
folder and v3's simulation code.

```bash
cd v3-safety-demo
pixi run python -m pytest tests                                              # about 50 s
pixi run python render.py --sheet docs/figures/go-no-go-sheet.jpg --n 16 --rng 1

# Phase 2 (2 workers, as the Mac's limit allows while another job runs)
pixi run python record_jobs.py --seeds 0 1 2 3 4 5 6 7 --workers 2          # about 18 min
pixi run python dataset.py --split train --jobs 0 1 2 3 --n 1200 --workers 2
pixi run python dataset.py --split val --jobs 0 1 2 3 --n 300 --workers 2 --mode both
pixi run python dataset.py --split test --jobs 4 5 6 7 --n 3000 --workers 2 --mode both
pixi run python train_yolo.py --name v1 --epochs 20                          # about 25 min, GPU
pixi run python evaluate.py --weights runs/v1/weights/best.pt --name v1

# Phase 3: the joined system in v3's jobs (2 workers each)
pixi run python run_guarded.py --hand none --detector perfect --name nobody_perfect_20        # about 45 min
pixi run python run_guarded.py --hand person --detector perfect --seeds 4 5 6 7 --name person_perfect
pixi run python run_guarded.py --hand person --detector yolo --seeds 4 5 6 7                 # the active model
pixi run python nobody_scan.py --version v2 --jobs 4 5 6 7 --name test_v2

# 30 Nov: detector v4 and its update test; the closed loop with separation monitoring and the floor scanner
pixi run python dataset.py --split val_extra --jobs 0 1 2 3 --n 900 --workers 2 --mode both
pixi run python dataset.py --split train_extra2 --jobs 0 1 2 3 --n 600 --workers 2 --mode both --focus near_robot
pixi run python train_yolo.py --name v4 --epochs 10 --train train train_extra train_extra2 train_negatives \
    --weights runs/v3/weights/best.pt                                                       # about 20 min, GPU
pixi run python evaluate.py --weights runs/v4/weights/best.pt --name v4 --current results/evaluation_v2.json
pixi run python nobody_scan.py --version v4 --weights runs/v4/weights/best.pt --threshold 0.05 \
    --jobs 4 5 6 7 --name test_v4
pixi run python release_check.py results/evaluation_v2.json results/evaluation_v4.json \
    --nobody results/nobody_test_v2.json results/nobody_test_v4.json --out results/release_v4.json
pixi run python run_guarded.py --hand person --detector yolo --seeds 4 5 6 7 --name person_yolo_v4_scanner
pixi run python run_guarded.py --hand none --detector yolo --name nobody_yolo_v4_20         # about 80 min
pixi run python compare_runs.py person_perfect_ssm person_yolo_v4 person_yolo_v4_scanner

# 1 Dec: detector v5 (the gripper false alarm), after v3's rack fix (4 workers)
pixi run python record_jobs.py --seeds 0 1 2 3 4 5 6 7 --workers 4                       # about 10 min
for s in 0 1 2 3; do pixi run python nobody_scan.py --version v4 --jobs $s --every 1 --lightings 2 \
    --mine-conf 0.01 --rng $((70+s)) --save train_negatives2 --name mine_v4_s$s & done; wait   # 39 pictures
# train_negatives2x5: the 39 pictures copied 5 times (empty label files), no new rendering
pixi run python train_yolo.py --name v5 --epochs 10 --train train train_extra train_extra2 train_negatives \
    train_negatives2x5 --weights runs/v4/weights/best.pt                                    # about 20 min, GPU
pixi run python evaluate.py --weights runs/v5/weights/best.pt --name v5 --current results/evaluation_v4.json
pixi run python nobody_scan.py --version v4 --jobs 4 5 6 7 --name test_v4_newracks
pixi run python nobody_scan.py --version v5 --weights runs/v5/weights/best.pt --threshold 0.1 \
    --jobs 4 5 6 7 --name test_v5
pixi run python release_check.py results/evaluation_v4.json results/evaluation_v5.json \
    --nobody results/nobody_test_v4_newracks.json results/nobody_test_v5.json --out results/release_v5.json
# failed rule 1 by one hidden hand: released by documented deviation (docs/details/detector-results.md)
pixi run python registry.py models/registry.json approve models/hand_v5.pt v5 --threshold 0.1 --imgsz 640
pixi run python registry.py models/registry.json activate v5
pixi run python run_guarded.py --hand person --detector yolo --seeds 4 5 6 7 --workers 4 --name person_yolo_v5
pixi run python run_guarded.py --hand none --detector yolo --workers 4 --name nobody_yolo_v5_20  # about 45 min

# A short video: one job, a person reaches in, the arm slows, holds and carries on (about 2 min, one process)
pixi run python demo_video.py              # docs/2-solution/images/demo-stop-and-resume.mp4 and .gif (not in git; shared on Drive)

# 3 Dec: data fingerprints and the frozen test procedure (test plan P2-1 and section 4.4), seconds each
pixi run python data_manifest.py                              # manifests/; add --check to verify the data
pixi run python freeze_procedure.py --name procedure_v1      # results/procedure_v1.json, signed
pixi run python freeze_procedure.py --check results/procedure_v1.json

# 3 Dec: the sealed test set (test plan P2-2), jobs never used; not measured until the final test
pixi run python record_jobs.py --seeds 23 27 31 21 25 29 20 24 28 22 26 30 --workers 4      # 10 min
pixi run python dataset.py --split sealed --jobs 20 21 22 23 24 25 26 27 28 29 30 31 --n 6000 --workers 4   # 42 min
pixi run python dataset.py --split sealed --jobs 20 21 22 23 24 25 26 27 28 29 30 31 --start 50 --n 5950 \
    --mode depth --workers 6                                          # the depth pictures (the first 50 done alone), 10 min
pixi run python dataset.py --split sealed --jobs 20 21 22 23 24 25 26 27 28 29 30 31 --start 6000 --n 1650 \
    --focus quota --rng 8 --mode both --workers 6                     # stop-zone hands for the quotas, 12 min
pixi run python data_manifest.py --sealed                            # manifests/sealed/, overlap check
```

`run_guarded.py` now defaults to `--rule ssm --scanner`; `--rule fixed --no-scanner` gives the 27 November set-up.

**v3's rack fix (30 Nov, racks fixed to the table) changed the scene** (4,132 state values against 4,118): the
recorded jobs in `data/jobs/` were recorded again on 1 December (the old ones are in `data/jobs_oldracks/`). The
frozen test pictures were rendered before the fix and are kept as they are. The closed-loop runs don't use the
recordings.

The recorded jobs, pictures and trained models (`data/`, `runs/`) are not committed; the commands above remake
them.
