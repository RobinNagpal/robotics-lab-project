# Phase 2: Is the Tube Really in the Fingers After the Pick?

## In short

- When an arm picks a tube and lifts it, the tube can stay behind in the rack, or rise with the fingers and
  then drop back into the rack.
- The robot must notice this **without asking the simulator**. A real robot can't ask.
- **The finger opening is enough.** No camera and no model are needed.
- In the test: **no false alarms** in 8 normal runs (16 picks), and **every one of 13 dropped tubes was
  noticed**, during the first straight-up lift, before the arm moves sideways.
- In the live run of the whole job since 18 Dec ([whole-job.md](../whole-job/whole-job.md)).

This check replaces the 4th Phase 2 watcher (the "not normal" detector), together with a check of the tubes in
their racks at the end of the job.

## Words

| Word | Meaning |
|---|---|
| **Finger opening** | the distance between the two fingers. A real gripper reports it |
| **Closed on nothing** | the fingers closed all the way: there is nothing between them |
| **Lift** | after closing, the arm first lifts the tube 10 cm straight up, then carries it |
| **Rim** | the top edge of the tube |

## Why the fingers can feel it

The gripper is told to close **4 mm narrower than the tube**:

- **With a tube between them**, the fingers stop on the tube's wall, at the tube's width.
- **With nothing between them**, they close all the way: 6 to 8 mm further.

The fingers hold the tube **3 cm below its rim**. If the tube stays behind, or drops back into the rack, the
fingers slide up the tube as the arm lifts. When they pass the rim, nothing is between them any more, and
they close. The first lift is 10 cm straight up, so this always happens **before the arm moves sideways**.

What a real robot could use, and what we use:

| Signal | Real robot has it? | Used? |
|---|---|---|
| Finger opening | yes, the gripper reports it | **yes** |
| Gripper motor force | yes (a Robotiq gripper even reports "stopped on an object" itself) | no: it changes too, but the opening is enough |
| Weight at the wrist force sensor | yes, the UR5e has one | **no**: a tube weighs only tens of grams, too little for the real sensor to feel |

## What we measured

We made the tube drop on purpose: once the arm had lifted it **1, 2 or 5 cm**, the grip was taken out of the
finger pads, and the tube fell back into the rack. We also ran normal picks.

| | Finger opening during the lift |
|---|---|
| Normal pick (more than 40 picks, both arms, medium and large tubes) | closes at most **1.2 mm** further |
| Tube drops back after rising 1, 2 or 5 cm (15 picks) | closes **5.6 to 7.8 mm** further |

The two never come close, so a simple rule is enough.

## The rule

| When | What the fingers do | What it means |
|---|---|---|
| Right after closing | they closed all the way (within 1 mm of fully closed, 35.5 mm) | the arm missed the tube |
| Lifting and carrying | they close all the way (within 1 mm of fully closed), for 30 ms in a row | the tube is no longer between them |

A normal hold sits at 40 to 44 mm. **Changed on 18 Dec:** the first version raised the alarm when the fingers
closed 3 mm further than right after closing. In the whole job (see [whole-job.md](../whole-job/whole-job.md))
that gave one false alarm: on seed 151, Arm B holds its tube for about 50 s while Arm A picks, and the opening
crept 3.1 mm narrower by itself (the simulated gripper slowly settling), with the tube firmly held. A dropped
tube always lets the fingers close all the way, so "all the way" is the rule now.

If either happens, the boss uses a new rule:

| Rule | When | Message | What the robot does |
|---|---|---|---|
| **R27** | picking | the tube is not in the fingers | stop: both arms hold still where they are, call a person |

Nothing has been poured yet, so nothing is lost.

## Test

Step 1b's own pick and carry, with the check on. The normal runs go all the way to the pouring point, so the
carry is checked for false alarms too.

| Runs | Result |
|---|---|
| 8 normal runs (16 picks: 6 scenes with medium tubes, 2 with large) | **no false alarms**, all 8 reached the pouring point |
| 13 tubes made to drop: after rising 1, 2 or 5 cm; Arm B and Arm A; medium and large tubes | **13 of 13 noticed** |

The same with the first and with the changed rule. With the changed rule, the alarm came 0.12 to 0.2 s after
the drop began (once 0.8 s), always during the 10 cm straight-up lift: the fingers close at the latest when
they pass the tube's rim.

## What it can't feel

- **A tube that slides down a little in the fingers but is still held.** It is still in the fingers, which is
  what this check is about. During the pour, the lip watcher sees it.
- **Where the dropped tube ended up** (standing in its cell, leaning, or fallen). A person checks, after R27.

## Where it is used

- Step 1b's pick and carry, with the check on (`step-4-failure-recovery/pick/`). Step 1b's own code is not
  changed.
- The "pick again" fix (Phase 1, rule R9) now uses the checked pick too.
- **The whole job** (`recovery.job`): Step 0, the pick with this check, the pour with every watcher, the put
  back and the put-back check, in one run. See [whole-job.md](../whole-job/whole-job.md).
- The older recovery runs (`recovery.run`) start from saved Step 1b runs, after the pick, so they don't run
  this check.

## How to run

From `v1-liquid-pouring/step-4-failure-recovery/`:

```bash
make pick-test       # 8 normal runs + 13 drops, 4 at a time, about 9 minutes
pixi run pytest -q tests/test_pick.py
```
