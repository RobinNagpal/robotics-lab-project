# v3 safety demo

A sample ML safety evaluation on the v3 centrifuge simulation: a camera model spots a person's hand reaching
into the robot's area and slows or stops the arm, and we test it the way a notified body would ask us to.

- [docs/where-we-are.md](docs/where-we-are.md): **start here**: what is done, what is waiting, what to run next
- [docs/plan.md](docs/plan.md): the plan (what, why, what we test, what we deliver)
- [docs/steps.md](docs/steps.md): the work broken into steps and two parallel tracks, and where each stands
- [docs/camera-check.md](docs/camera-check.md): which camera the safety feature uses, with the go / no-go pictures
- [docs/detector.md](docs/detector.md): the hand detector (YOLO + depth + a fixed rule), its data, and the known
  limitations found so far; results in [docs/detector-results.md](docs/detector-results.md)
- [docs/safety-layer.md](docs/safety-layer.md): the safety layer (Track B)
- [docs/integration.md](docs/integration.md): the two joined, in real v3 jobs with a person reaching in
- [docs/separation.md](docs/separation.md): **how the arm reacts** (from 30 Nov): speed and separation
  monitoring (ISO/TS 15066), the controlled stop, the floor scanner, and their results

v3 is not changed: everything here imports v3's code and adds to its scene from outside.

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
| `compare_runs.py` | the closed-loop runs side by side: contacts, gaps, stop times, time held and slowed |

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
| `tests/` | 92 tests: v3's scene, physics and cameras unchanged; zones, hand, reaches; guard, watchdog, normal layer; log, registry, signing; the joined parts; separation distances, the robot's outline, the controlled stop, the floor scanner |

## How to run

The demo has its own environment (`pixi.toml`: v3's simulation packages plus YOLO); it sets `PYTHONPATH` to this
folder and v3's simulation code.

```bash
cd v3-safety-demo
pixi run python -m pytest tests                                              # about 20 s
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
# failed rule 1 by one hidden hand: released by documented deviation (docs/detector-results.md)
pixi run python registry.py models/registry.json approve models/hand_v5.pt v5 --threshold 0.1 --imgsz 640
pixi run python registry.py models/registry.json activate v5
pixi run python run_guarded.py --hand person --detector yolo --seeds 4 5 6 7 --workers 4 --name person_yolo_v5
pixi run python run_guarded.py --hand none --detector yolo --workers 4 --name nobody_yolo_v5_20  # about 45 min
```

`run_guarded.py` now defaults to `--rule ssm --scanner`; `--rule fixed --no-scanner` gives the 27 November set-up.

**v3's rack fix (30 Nov, racks fixed to the table) changed the scene** (4,132 state values against 4,118): the
recorded jobs in `data/jobs/` were recorded again on 1 December (the old ones are in `data/jobs_oldracks/`). The
frozen test pictures were rendered before the fix and are kept as they are. The closed-loop runs don't use the
recordings.

The recorded jobs, pictures and trained models (`data/`, `runs/`) are not committed; the commands above remake
them.
