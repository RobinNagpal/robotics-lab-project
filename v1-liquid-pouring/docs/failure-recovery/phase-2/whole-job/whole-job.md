# The Whole Job in One Run

## In short

- Until now, the recovery runs started from a saved state where both tubes were already at the pouring point.
  The pick, and the pick check, never ran in them.
- Now one run does **the whole job**, with every model and check in it: find the tubes, pick and carry them,
  pour with every watcher, put them back, and check the racks at the end.
- **Nothing that worked before was changed.** The pick is Step 1b's own code, the pour and the put back are the
  same session as before, and the old runs from saved states work as before.
- In a 7-run test, **every model and check ran in its turn, and every alarm was right.** One false alarm found
  on the way (the pick check) was fixed.

## What runs, in order

| Step of the job | Model or check | Camera or sensor |
|---|---|---|
| 0. Find the racks and tubes | Step 0 detector (YOLO) | overhead camera |
| 1. Pick and carry both tubes | Step 1 grasp network | wrist camera |
| 1. Is the tube in the fingers? | **Pick check** (R27) | finger opening |
| 2. Pour: the amount | level network | pour camera |
| 2. Pour: spills | spill network | tray camera |
| 2. Pour: the lip over the opening | lip networks | pour camera and lip camera |
| 2. Pour: the tube moving in the fingers | finger-opening rule | finger opening |
| Deciding and fixing | the boss's rule book | |
| 3. Put back | Step 3 | |
| 4. Are the tubes where they should be? | **Put-back check** (R28), Step 0 detector | overhead camera |

Still taken from the simulator, as before: the scale (the true ball count; the receiver is held in the air, so
there is nowhere to put a real scale), and where the receiver's opening is when the source first moves in.
Large tubes still need the cheat, so this is for medium tubes.

## How it is joined without changing anything

The saved states were made by running Step 1b and saving the whole simulation where it ended. The recovery run
then loaded that state into the scene with the tray, the waste beaker, the check rack and their cameras. Those
parts are fixed to the table, so the state fits both scenes.

The whole job does exactly that, in memory instead of through a file: Step 1b runs as it always did, now with
the pick check, and where it ends goes straight into the same recovery session. If the pick check raises R27,
the job stops there.

The video shows the pick from further back, so both arms and all the racks stay in sight, then the pour as
before.

## Test: 7 runs

Medium tubes, every watcher and both checks on.

| Run | Pick | Pour | Put back and check | Right? |
|---|---|---|---|---|
| Normal, seed 151 | ok | 49.0% | ok | yes |
| Normal, seed 153 | ok | a little too much, poured off into the waste beaker: 50.0% | ok | yes |
| Normal, seed 154 | ok | topped up: 50.0% | ok | yes |
| Normal, seed 158 | ok | 48.5% | **R28**: source in the wrong cell, receiver 61 mm out of its cell | yes: the old Step 3 put-back problem on this scene, caught |
| Pick drop, seed 153: the source made to drop back after rising 2 cm | **R27**: stopped at the pick | | | yes |
| Big spill, seed 153 | ok | **R22**: 23 balls spilled, pour stopped | **R28**: source in the wrong cell | yes: both real |
| Lip jump, seed 154 | ok | **R10**, then **R26**: too far to line up, pour stopped at 23.5% | receiver in the check rack, check ok | yes |

So every model and check ran in its turn, no alarm was false, and every problem was noticed. The two R28s are
the old Step 3 put-back problem (set aside), which the put-back check now catches.

**Found on the way:** the first try of the normal run on seed 151 stopped at the pick with R27, but the tube was
held. Arm B holds its tube for about 50 s while Arm A picks, and the finger opening crept 3.1 mm narrower by
itself. The pick check's rule was changed from "3 mm narrower than at the close" to "closed all the way", which
is what a dropped tube does every time. See [pick-check.md](../pick-check/pick-check.md).

## Videos

- [videos/whole-job-seed154.mp4](videos/whole-job-seed154.mp4): the whole job on seed 154. The pick and carry (shown
  twice as fast), the pour with a top-up to 50.0%, the put back, and the put-back check's overhead picture.
- [videos/pick-drop-seed153.mp4](videos/pick-drop-seed153.mp4): the source slips back into its rack during the lift;
  Arm B's fingers close all the way and the job stops (R27).

## Each run takes

About 4 to 8 minutes of computer time at 4 runs at a time: the pick and carry about 1.5 to 2 minutes, the pour
and the put back the rest.

## How to run

From `v1-liquid-pouring/step-4-failure-recovery/`:

```bash
make job-test        # the 7 runs above, 4 at a time, with videos into runs/job/videos (about 20 min)
pixi run python -m recovery.job --seeds 154 --cases normal --workers 1 --film     # one whole job, filmed
```

`--cases` takes `normal`, `pick-drop`, or any failure case of the recovery test (`recovery.faults.CASES`).
