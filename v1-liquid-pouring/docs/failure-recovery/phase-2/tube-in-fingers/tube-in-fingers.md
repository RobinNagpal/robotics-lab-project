# Phase 2, Watcher 2: the Tube in the Fingers

v1 is a simulated lab task. Arm B holds the source tube and tips it to pour small 7 mm balls ("liquid") into the
receiver, which Arm A holds still. While it tips, the source can **turn or slide in Arm B's fingers** (failure 4),
or **fall out** (failure 8).

In [Phase 1](../../phase-1/phase-1.md) this watcher cheated: it asked the simulator exactly where the tube sat
in the fingers. The normal pour cheated too: at every moment it read the tube's true place in the fingers and
corrected the arm with it.

This page is about **medium tubes**, and about doing this **without a camera and without a model**: only
with what the robot feels and knows itself.

## Words used on this page

| Word | Meaning |
|---|---|
| **Source** | the tube poured **from**. Arm B holds it and tips it |
| **Receiver** | the tube poured **into**. Arm A holds it still |
| **Fill** | how full the source is: balls in it ÷ balls in a full medium tube (150) |
| **Arm angle** | how far Arm B has been told to tip the tube. The robot always knows it |
| **Finger opening** | how far apart the two finger pads are. A real gripper reports it |
| **The cheat** | the pour reading the tube's true place in the fingers from the simulator (Step 2) |
| **Normal pattern** | what a normal pour looks like, measured beforehand: here, at which arm angle the first ball lands, for each fill |

## The idea

Measure what a **normal** tilt looks like for medium tubes at each fill (10% to 80%). During a real pour, compare
what the robot feels with that normal pattern. If something is clearly different, the tube has moved, and the
boss steps in with the Phase 1 rules (make it safe; put the source back and pick it again).

The movement itself stays programmed. The pattern and the rules only **raise the alarm**.

## What a robot can feel without a camera

We added a force and twist sensor between Arm B's wrist and its gripper (the UR5e arm has one built in), and
recorded medium pours: normal ones, and ones with Phase 1's turn, slide and drop made on purpose.

| What happened | Wrist twist | Wrist force | Finger opening |
|---|---|---|---|
| Tube **fell** | huge jump | huge jump | opens 60 mm |
| Tube **turned** 15 to 18° | 0.01 N m, smaller than a normal pour's own wobble (0.03 N m) | no clear change | **opens about 1 mm** |
| Tube **slid** 6 to 7 mm | no change | no change | no change |

- **Force and twist can't feel a turn or a slide:** a medium tube with its liquid weighs only tens of grams, so
  moving it a few millimetres hardly changes what the wrist feels. A real UR5e's sensor is coarser still
  (about 0.2 N m, from its data sheet as we remember it; not checked).
- **Force does feel bumps clearly:** when the grippers touch, or a slid tube hits something.
- **The finger opening does feel a turn:** a turned tube pushes the pads apart a little.
- **A slide can't be felt at all.** It moves the lip off the opening, so the **lip and spill watchers** catch it.

## Step 1: do medium tubes need the cheat?

7 medium test scenes, each poured as it was left by Step 1b (59 to 87% full), with and without the cheat, reading
the scale:

| | In 48 to 52% | Spilled | Lip off its place (most) |
|---|---|---|---|
| With the cheat | 7 of 7 | 0 | up to 3.9 mm |
| **Without the cheat** | **6 of 7** (one at 53.0%) | **0** | up to 2.8 mm |

**Medium tubes don't need the cheat.** They turn only 1 to 6° in a normal pour.

**Large tubes do.** Some starts called "size150" really hold a large 200 mm tube (Step 1b asked for a medium tube
and got a large one; the start's own record says so). Without the cheat, a large tube held 3 cm below its rim
turned **14 to 37°** once it was half full or more, and up to 135 balls missed. This is v1's finger pads having
no grip against turning (v3 added that). Large tubes are left out here.

## Step 2: the normal pattern

8 medium scenes not used for testing, filled to 10, 20, ... 80% (balls taken out first), no cheat. Arm B tips
slowly until the first ball lands in the receiver (the scale sees it), pours on for 3 s, and tips back. 56 probes
(70 and 80% only where the source held that many balls).

| Fill | Probes | First ball lands at arm angle: average (range) |
|---|---|---|
| 10% | 8 | 92.2° (91.7 to 92.6) |
| 20% | 8 | 90.6° (90.1 to 91.1) |
| 30% | 8 | 89.8° (89.1 to 90.3) |
| 40% | 8 | 88.6° (87.9 to 89.1) |
| 50% | 8 | 88.0° (87.5 to 88.4) |
| 60% | 8 | 87.5° (86.3 to 88.8) |
| 70% | 5 | 86.4° (84.7 to 88.4) |
| 80% | 3 | 85.4° (84.5 to 87.0) |

The fuller the tube, the sooner the balls come, and different scenes agree to within about 2°.

![The normal pattern, and the finger opening when the tube turns](images/normal-pattern-and-finger-opening.png)

## Step 3: turns made on purpose

**Made while the arm moves in, with the tube still upright:** the turn mostly **springs back**. A 15° turn was
only 1 to 5° by the time the balls started, so the first ball came at its normal angle. Not a danger.

**Made in the middle of the pour (receiver 20% full), with the tube tipped** (the Phase 1 case): here the turn
stays, and a turn that makes the tube tip **less** keeps growing, to about **35°**. 4 test scenes, each turn both
ways, no cheat, no recovery:

| Turn made | Spilled (balls) | Level at the end |
|---|---|---|
| none | 0, 0, 0, 0 | all in 48 to 52% |
| 5° | 0 to 7 | all in 48 to 52% |
| 10° | 0 to 73 | 3 of 8 fail (31 to 47%) |
| 15° | 10 to 81 | 3 of 8 fail (27 to 30%) |

### Two ways to notice it, both without a model

| Rule | How | Turns of 10 or 15° | Turns of 5° | False alarms in normal pours |
|---|---|---|---|---|
| **Finger opening** | the fingers open more than **0.3 mm** wider than their narrowest so far in this pour | **16 of 16, after 0.2 to 0.4 s** | 3 of 8 | **none** (normal pours widen at most 0.10 mm; one probe 0.23 mm, in 77 runs) |
| **Normal pattern** (backup) | the arm is 3° past the normal first-ball angle for the fill now, and no ball has come for 1.5 s | 6 of 8 that tip less, after 5 to 11 s; 0 of 8 that tip more | 0 of 8 | none |

The finger-opening rule is fast and catches every turn that matters. The 5° turns it misses did no harm. The
normal-pattern rule is slow, and only sees turns that make the tube tip less, so it is a backup.

**On a real gripper:** the Robotiq gripper reports its opening in steps of about 0.3 to 0.4 mm (from memory, not
checked). A 0.3 mm limit is about one step, so a real robot would see the 15° turns surely and the 10° turns only
just.

## Step 4: do we need a model?

**Not for medium tubes.** Simple rules are enough:

| Failure | Rule |
|---|---|
| Tube falls (8) | the fingers suddenly open wide, and the weight on the wrist is gone |
| Tube turns (4) | the fingers open more than 0.3 mm wider than their narrowest so far in the pour; backup: the normal pattern |
| Tube slides (4) | not felt: the lip and spill watchers catch what it causes |

A model would earn its place if the pattern depended on many things at once (different tubes, grip heights,
liquids), or to look at all these signals together for anything unusual. That is the job of Phase 2's
**"not normal" detector** (watcher 4), which can use these same signals.

## What this gives failure prevention

- Medium tubes can pour **without the cheat**: the arm no longer needs to know the tube's true place in the
  fingers.
- The **normal pattern** says where the first ball comes for each fill, so a pour knows how far to tip before
  anything should flow.
- **Large tubes** held near the rim turn a lot once half full. To prevent it: grip lower, or give the pads grip
  against turning (as v3 did). Not done here.

See also [failure prevention](../../../failure-prevention/failure-prevention.md), Part 3.

## Not done yet

- The rules are not yet in the live pour: the finger-opening rule as the boss's R8 alarm, with the cheat off for
  medium tubes, then Phase 1's turn, slide and drop cases again, with a video.
- Turns only of 5, 10 and 15°, made at 20% full, on 4 test scenes; slides only from Phase 1.

## How to run

From `step-4-failure-recovery/`:

```bash
pixi run python -m grip.run --plan nocheat    # step 1: 14 pours, about 2 min at 4 workers
pixi run python -m grip.run --plan table      # step 2: 64 probes, about 5 min
pixi run python -m grip.run --plan turns      # step 3: turns while moving in, 84 probes, about 6 min
pixi run python -m grip.run --plan midturns   # step 3: turns in the middle of the pour, 28 pours, about 5 min
pixi run python -m grip.analyse --figure ../docs/failure-recovery/phase-2/tube-in-fingers/images/normal-pattern-and-finger-opening.png
```

The code is in `step-4-failure-recovery/grip/`: `sense.py` (the wrist sensor, the feel log, the cheat switch),
`run.py` (the runs), `analyse.py` (these tables and the chart). Results go to `runs/grip/` (not in git).
