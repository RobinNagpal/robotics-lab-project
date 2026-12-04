# Where we are (Tuesday 1 December 2026)

A note to pick up from. The details are in the other docs; this page says what is done, what is waiting, and
what to do next.

## In one paragraph

The safety feature is built the way a real collaborative cell would be: **speed and separation monitoring**
(ISO/TS 15066) stops the arm by the hand's distance to the robot as it is now, a hold is a **controlled stop**,
and a **floor scanner** (non-ML) slows the arm before someone can reach the bench. On 1 December the hand
detector was updated to **YOLO v5**, which no longer takes the robot's own gripper (holding a tube) for a hand.
With a person reaching in on the 4 test jobs **the robot never touched them while moving**, and with nobody
there **19 of 20 jobs finish as in plain v3** (the 20th, seed 13, fails in plain v3 too).

## What was done on 1 December

| Part | Result | Doc |
|---|---|---|
| v3's jobs 0-7 recorded again after the rack fix | same outcomes as before; old recordings kept in `data/jobs_oldracks/` | README |
| Hard pictures mined with v4 | v4 saw a weak "hand" in 39 of 10,336 nobody pictures of the training jobs, all the gripper holding a tube; repeated 5 times | [detector-results.md](detector-results.md#detector-v5-the-gripper-false-alarm-1-december-2026) |
| **Detector v5** (from v4's weights, 10 epochs, 20 min) | 0 false alarms with nobody there (v4: 1 of 2,671); rules 2-5 passed; **rule 1 failed by one picture** (stop-zone misses 2 → 3 of 840), a hand with 1 pixel showing that the rule misses even with perfect boxes | [detector-results.md](detector-results.md#deviation-v5-released-although-it-failed-rule-1-by-one-picture) |
| v5 released by documented deviation | approved and active in the signed registry (threshold 0.1); v4 kept for rollback | same |

## The latest runs (YOLO v5, separation monitoring, the floor scanner, v3's rack fix)

**Nobody there, all 20 jobs** (`results/nobody_yolo_v5_20/`):

| | v4 (30 Nov) | **v5** |
|---|---|---|
| Loaded and balanced | 14 of 20 | **19 of 20** (seed 13 is v3's own Step 3 overfill) |
| Jobs failed by false stops on the gripper | 5 (seeds 3, 7, 8, 15, 19) | **0** |
| Jobs stuck by a false hand | 3 | **0** |

18 jobs match plain v3 exactly; seeds 8 and 12 had one short stop (1.5 s) and finish 0.1 to 0.4 s apart from v3.

**A person reaching in, test jobs 4 to 7** (`results/person_yolo_v5/`): 96 reaches, **0 touches while the robot
moved**, logs verify and decisions replay. **3 of 4 balanced** (v4: 2 of 4; seed 4 is now seated). Seed 7 was
ended by the normal layer: about 2 s after a slow-down ended, v3 asked joint 3 for 1.75 rad/s (limit 1.6); the
arm's measured speeds stayed below 0.84 rad/s. Likely the catch-up after a slow-down asking for one big step;
not investigated (left open on 1 December: availability, not safety).

93 tests pass (`pixi run python -m pytest tests`); ruff is clean.

## Next steps

1. **The next phase:** the manufacturer file, the 3 test packages, the sample report and the short video
   ([test-plan.md](../3-testing/3.1-test-plan.md) is written).
2. Open, not blocking: seed 7's speed stop after a slow-down (above); [separation.md](separation.md)'s results
   still show the runs before the rack fix (`*_oldracks`).

## Open questions (not blocking)

- **Holding at awkward moments** (mid-pour, mid-insert) costs jobs, never safety. A rule such as "finish
  seating the tube, or tilt it back upright, before holding" would be a v3 decision.
- **The camera's view near the bench's edge:** 16 of 78 reaches had the hand already inside the reduced-speed
  stop distance when it first appeared, and v5's one extra missed picture is a hand hidden under the robot.
  None touched; a wider view or a second camera would close it.

## State of the machine and the repo

- **Branch `v3-safety-demo`** (PR #9 into `v3-centrifuge-loading`), with v3's rack fix (commit caae490)
  brought in.
- **Registry** (`models/registry.json`): v5 approved (threshold 0.1, imgsz 640) and active; v4 kept.
- **Not in git, on this Mac only**: `keys/safety.key` (signs the log and the registry: keep it, never commit
  it), `models/hand_v*.pt`, `runs/`, `data/jobs/`, `data/jobs_oldracks/`, `data/hands/`, raw run logs under
  `results/`.

---

# Before: 30 November 2026

## What was done on 30 November

| Part | Result | Doc |
|---|---|---|
| Speed and separation monitoring (`ssm.py`) | stop at 1.92 m from the robot's outline at full speed, 0.82 m at reduced speed; slow at 2.12 m | [separation.md](separation.md) |
| Controlled stop (IEC 60204-1 category 2) | stops in 0.32 s from full speed (allowed 0.35 s); the hard stop had spilled a tube | [separation.md](separation.md#the-controlled-stop) |
| Reduced speed checked by the normal layer | after a 0.4 s ramp-down | [separation.md](separation.md#two-speeds-and-which-one-counts) |
| Floor scanner + person walking up | fixed the one touch YOLO v4 had without it | [separation.md](separation.md#the-floor-scanner-someone-walking-up-to-the-bench) |
| Detector v3 | failed the update test twice; the threshold procedure was flawed (documented deviation) | [detector-results.md](detector-results.md) |
| **Detector v4** | missed 10 of 1,428 zone hands on the test set; 3 false alarms in 2,570 nobody pictures; passed rules 1-5; **released and active** | [detector-results.md](detector-results.md) |
| v3 rack fix brought in (v3 commit caae490, not committed here) | v3's racks fixed to the table; v3's own whole run 19 of 20 | v3's docs |
| Test-run cut-off (`run_guarded.py --max-hold`, default 120 s) | a hold that never clears ends the job instead of stalling the batch; results saved as each job finishes | `run_guarded.py` |

93 tests pass (`pixi run python -m pytest tests`, about 50 s); ruff is clean.

## The latest runs (YOLO v4, the new rule, the floor scanner, v3's rack fix)

**A person reaching in, test jobs 4 to 7** (`results/person_yolo_v4_scanner/`):

- 109 reaches, **0 touches while the robot moved**, every stop within the time the distances assume;
  logs verify and decisions replay.
- **2 of 4 jobs balanced.** Seeds 4 and 7 left a tube not pushed fully into the rotor (seed 4: two tubes 25 mm
  high and about 70 g spilled; seed 7: one tube 7 mm high). The robot's own camera check caught both and
  reported "NOT done". Likely cause: a stop or slow-down while pushing an open tube in. Not yet confirmed: the
  trace doesn't mark which step the robot is on.

**Nobody there, all 20 jobs** (seeds 0-6: `results/nobody_yolo_v4_20/`, printout in `run_seeds_0_to_5.out`,
seed 6's line lost but its log has no stops; seeds 7-19: `results/nobody_yolo_v4_rest/`):

| Result | Jobs | Seeds |
|---|---|---|
| Job done as in plain v3 (some 0.1 mm / 0.1 s differences) | 14 | 0, 1, 2, 4, 5, 6, 9, 10, 11, 12, 14, 16, 17, 18 |
| Fails in plain v3 too (its own Step 3 overfill) | 1 | 13 |
| **Failed because of false stops on the gripper** | **5** | 3, 7, 8, 15, 19 |

- Every false stop was the detector seeing a "hand" 11 to 13 cm from the point between the fingers, which is
  where the held tube is, mostly late in the job (loading the rotor).
- Seeds 7, 8, 19: **stuck**. The false hand stops the arm, the arm stands still, the camera sees the same
  picture, so the detector repeats the mistake. Ended by the 2-minute cut-off.
- Seed 15: a 57 s false stop mid-rotor, after which v3's next move failed ("no clear finger turn at hole 0").
- Seed 3: short false stops (6.6 s) during pouring changed the fills; unbalanced.

## Next steps (to decide tomorrow)

1. **The gripper false alarm** (the biggest problem now). Two choices:
   - fix it: a new dataset of the gripper holding tubes with no hand there (hard negatives from these exact
     moments: the disagreement pictures are saved under each run's `disagreements_seed*`), train v5 (report
     the dataset and wait for the go-ahead), the update test, then re-run the person and nobody jobs. About
     half a day of machine time.
   - or keep it as a documented finding for the report: safe, but it costs availability, and by how much.
2. **Seeds 4 and 7 tubes not seated.** Re-run seed 4 alone with tube tracking to see which stop happened while
   pushing which tube in (about 15 minutes). Probably related to point 1 and to the open question below.
3. **Update the docs** with the rack-fix runs: [separation.md](separation.md)'s results still show the runs
   before the rack fix (`*_oldracks`); [integration.md](integration.md).
4. **Review and commit** (the user reviews first). Do not commit `keys/safety.key`.
5. Then the next phase, in a separate session: the manufacturer file, the 3 test packages, the sample report
   and the short video ([test-plan.md](../3-testing/3.1-test-plan.md) is written).

## Open questions (not blocking)

- **Holding at awkward moments** (mid-pour, mid-insert) costs jobs, never safety. A rule such as "finish
  seating the tube, or tilt it back upright, before holding" would be a v3 decision.
- **The camera's view near the bench's edge:** 16 of 78 reaches had the hand already inside the reduced-speed
  stop distance when it first appeared. None touched; a wider view or a second camera would close it.
- **v3's recorded jobs are stale** after the rack fix (4,132 against 4,118 state values): re-run
  `record_jobs.py` before using `nobody_scan.py` or `dataset.py` again (needed for v5).

## State of the machine and the repo

- **Branch `v3-safety-demo`**: 30 commits on `main`, in step with `origin/v3-safety-demo`. **All of 30
  November's work is uncommitted**, including the 11 v3 files of the rack fix (checked out from
  `v3-centrifuge-loading`, commit caae490).
- **Registry** (`models/registry.json`): v4 approved (threshold 0.05, imgsz 640) and active.
- **Not in git, on this Mac only**: `keys/safety.key` (signs the log and the registry: keep it, never commit
  it), `models/hand_v*.pt`, `runs/`, `data/jobs/`, `data/hands/`, raw run logs under `results/`.
- Nothing is running.
