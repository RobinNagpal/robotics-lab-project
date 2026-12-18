# Phase 2, Watcher 2: the Tube in the Fingers

## In short

- While Arm B tips the source, the tube can **turn** or **slide** in its fingers (failure 4), or **fall out**
  (failure 8).
- In Phase 1 the robot asked the simulator exactly where the tube was in its fingers. A real robot can't.
- We found that for **medium tubes** we need **no camera and no model**. The robot's own fingers tell it enough:
  when the tube turns, it pushes the fingers a little further apart.
- We use **simple rules**, not a model, because we only have one kind of tube (medium). With many kinds of
  tubes, a model would make more sense.

## Words

| Word | Meaning |
|---|---|
| **Source** | the tube we pour **from**. Arm B holds it and tips it |
| **Receiver** | the tube we pour **into**. Arm A holds it still |
| **Fill** | how full the source is. 50% = half full |
| **Arm angle** | how far Arm B tips the tube. The robot always knows this |
| **Finger opening** | the distance between the two fingers. A real gripper reports it |
| **The cheat** | the pour asking the simulator where the tube really is in the fingers, and correcting for it |
| **Normal pattern** | what a normal pour looks like, measured beforehand |

## The idea

The idea: measure how a **normal** tilt looks for medium tubes at each fill (10% to 80%). During a real pour,
compare with that. If something is clearly different, the tube has moved, and the boss steps in.

The arm's movement stays programmed. The rules only **raise the alarm**.

We did it in 4 steps.

## What the robot can feel without a camera

We added a force sensor at Arm B's wrist (the real UR5e arm has one built in). Then we made the tube turn,
slide and fall on purpose, and looked at what changed:

| What happened | Force at the wrist | Finger opening |
|---|---|---|
| Tube **fell** | jumps a lot | opens 60 mm |
| Tube **turned** 15° | hardly changes (less than normal wobble) | **opens about 1 mm** |
| Tube **slid** 6 mm | no change | no change |

- **The force can't feel a turn or a slide.** A medium tube with its liquid is very light (tens of grams), so
  the force hardly changes.
- **The finger opening can feel a turn.** A turned tube pushes the fingers apart.
- **Nothing can feel a slide.** But a slide moves the tube's lip away from the opening, so balls miss. The
  **spill watcher** sees that.

## Step 1: do medium tubes need the cheat?

We poured 7 medium tubes with and without the cheat:

| | Ended in 48 to 52% | Spilled |
|---|---|---|
| With the cheat | 7 of 7 | 0 |
| **Without the cheat** | **6 of 7** (one at 53.0%) | **0** |

**Medium tubes don't need the cheat.** They only turn 1 to 6° in a normal pour.

**Large tubes do.** Without the cheat, a large tube turned 14 to 37° once it was half full or more, and many
balls missed. This is because v1's fingers have no grip against turning (v3 fixed this). We left large tubes
out.

(We found this by accident: a few starts named "size150" really hold a large tube. We now check each start's
real size.)

## Step 2: the normal pattern

We filled medium tubes to 10%, 20%, ... 80% and tipped them slowly. We wrote down **the arm angle when the
first ball landed** in the receiver.

| Fill | First ball at arm angle (average) |
|---|---|
| 10% | 92.2° |
| 20% | 90.6° |
| 30% | 89.8° |
| 40% | 88.6° |
| 50% | 88.0° |
| 60% | 87.5° |
| 70% | 86.4° |
| 80% | 85.4° |

The fuller the tube, the sooner the balls come out. Different tubes agree to within about 2°. (56 tries on 8
scenes.)

![The normal pattern, and the finger opening when the tube turns](images/normal-pattern-and-finger-opening.png)

## Step 3: turning the tube on purpose

**Turned at the start, while the tube is still upright:** the turn mostly springs back by itself. No danger.

**Turned in the middle of the pour, while tipped** (the dangerous case): the turn stays, and can grow to about
35°. Then many balls miss.

| Turn | Balls spilled | Pour result |
|---|---|---|
| none | 0 | all good |
| 5° | 0 to 7 | all good |
| 10° | 0 to 73 | 3 of 8 failed |
| 15° | 10 to 81 | 3 of 8 failed |

### How to notice it (no model)

| Rule | How it works | Caught 10° and 15° turns | Caught 5° turns | False alarms |
|---|---|---|---|---|
| **Finger opening** | the fingers open **more than 0.3 mm** wider than they were | **16 of 16, within 0.4 seconds** | 3 of 8 | **none** in 77 normal runs |
| **Normal pattern** (backup) | the arm is tipped past the normal angle for this fill, but no ball comes | 6 of 8 (only one turning direction), after 5 to 11 seconds | 0 of 8 | none |

- The **finger-opening rule** is fast and catches every turn that matters.
- The 5° turns it misses did no harm.
- The **normal-pattern rule** is slow, so it is only a backup.

**On a real gripper:** the real gripper measures its opening in steps of about 0.3 to 0.4 mm (from memory, not
checked). So a real robot would surely see 15° turns, and 10° turns only just.

## Step 4: do we need a model?

**No, not for medium tubes.** Simple rules are enough:

| Problem | Rule |
|---|---|
| Tube falls | the fingers suddenly open wide |
| Tube turns | the fingers open more than 0.3 mm wider |
| Tube slides | not felt; the spill watcher sees the balls that miss |

A model would help with many kinds of tubes, or to watch all signals together for anything unusual. That would
have been the job of the **"not normal" detector** (watcher 4), which was dropped (18 Dec).

## For failure prevention

- Medium tubes can pour **without the cheat**.
- The **normal pattern** tells the pour how far to tip before balls should come.
- **Large tubes** held near the top turn a lot. To prevent it: grip lower, or give the fingers grip against
  turning (as v3 did). Not done here.

See also [failure prevention](../../../failure-prevention/failure-prevention.md), Part 3.

## In the live pour (16 Dec)

The rules are now in the boss, and for medium tubes the cheat is off. (Switch: `--watchers phase2`. Without
it, the pour works as in Phase 1.)

| What the robot notices | Rule | What the boss does |
|---|---|---|
| The fingers open **more than 0.3 mm** wider than their narrowest in this pour | R8: the tube moved in the fingers | stop the pour: tip back, put both tubes back, receiver to the check rack |
| The lip moves off the opening **a second time** in one pour, after lining up | R8 (the tube must be sliding) | the same |
| The fingers suddenly open wide, **or close on nothing** | R2: the tube fell out | stop everything, call a person |

### Why it stops instead of picking the tube again

In Phase 1, a turned tube was **picked again** (rule R9). We tried that here too:

- The pick worked.
- But in the next pour the receiver **fell over** and all its balls spilled, both times we tried.
- Our guess (not proven): the second pick holds a medium tube low, 2 cm above the rack. Without the cheat, the
  pour does not know well enough where the lip is.

So for now the boss stops and a person checks the receiver. Making the second pick work without the cheat is a
later task.

### Small test: 12 runs on 4 medium scenes, about 15 minutes

| Run | Scene | What the robot noticed | Result |
|---|---|---|---|
| normal pour | 151 | nothing | **pass** (49.0%) |
| normal pour | 153 | nothing | **fixed** (53.5%, poured off to 50.0%) |
| normal pour | 154 | nothing | **pass** (topped up to 50.0%) |
| normal pour | 158 | nothing | 48.5%, right; then the receiver was not put back well (old put-back problem, set aside) |
| **tube turned** about 11° | 153 | fingers 0.47 mm wider, **1.7 s** after the turn began | stopped at 25.5%, 1 ball spilled, receiver to the check rack |
| **tube turned** about 10° | 154 | fingers 0.39 mm wider, **1.7 s** after the turn began | stopped at 23.5%, 1 ball spilled, receiver to the check rack |
| **tube slid** 6 mm | 153 | lip off, lined up; lip off **again**: sliding | stopped at 48.5%, 1 ball spilled, receiver to the check rack |
| **tube fell** | 153 | fingers opened 15 mm, **0.04 s** later | stopped everything |
| big spill | 153, 154 | tray camera: 15 and 16 new balls | stopped, receiver to the check rack (see the spill page) |
| small spill | 153 | nothing (this scene spilled nothing) | **fixed** (poured off to 50.0%) |
| lip pushed away | 153 | lip off (still the simulator's truth) | **fixed** (48.5%, 1 ball spilled) |

- **No false alarms** in the normal pours: the cheat off and the new rules did not disturb them.
- **Every turn, slide and fall was noticed**, and each time almost nothing spilled.
- In Phase 1, with the cheat, a turned tube was lined up and the pour finished. Without the cheat, the pour
  stops and a person finishes it. That is safer, but less work gets done.
- Before the "stop instead of picking again" change, the turn and slide runs picked the tube again and lost
  the receiver (69 and 74 balls spilled).
- Three runs had trouble putting the tubes back at the end (normal 158, big spill 153, turn 153). That is the
  old Step 3 put-back code, set aside for this work.

**Video:** [videos/turn-live.mp4](videos/turn-live.mp4) (scene 154). The tube turns, the fingers open 0.39 mm,
the boss stops the pour, and the tubes go back.

## How to run

From `step-4-failure-recovery/`:

```bash
pixi run python -m grip.run --plan nocheat    # step 1: 14 pours, about 2 min
pixi run python -m grip.run --plan table      # step 2: 64 tries, about 5 min
pixi run python -m grip.run --plan turns      # step 3: turns at the start, 84 tries, about 6 min
pixi run python -m grip.run --plan midturns   # step 3: turns in the middle of the pour, 28 pours, about 5 min
pixi run python -m grip.analyse --figure ../docs/failure-recovery/phase-2/tube-in-fingers/images/normal-pattern-and-finger-opening.png
```

The code is in `step-4-failure-recovery/grip/`. The rules in the live pour are in `recovery/session.py`
(`_look_phase2`).
