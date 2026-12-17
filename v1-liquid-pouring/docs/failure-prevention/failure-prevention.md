# v1 Failure Prevention: What v1 Already Does

v1 is a simulated lab task. Two robot arms pour "liquid" (small balls) from one test tube into another until the
second tube is 50% full, then put both tubes back in racks. Over Steps 0 to 3 we built many things that stop
failures **before** they happen. This page collects them in one place, step by step, and then says what
Phase 1 of the failure work adds to prevention.

**Prevention or recovery?** If the pour carries on as normal, it is prevention (this page). If the robot must
stop the pour, or decide what to do with a wrong result, it is recovery
([failure recovery](../failure-recovery/phase-1/phase-1.md)).

- What happens when a failure still happens: [failure recovery](../failure-recovery/phase-1/phase-1.md).
- The plan for adding failure recovery to v1: [plan.md](../failure-recovery/plan.md).
- The general (not v1) failure lists this page follows:
  [what can go wrong](../../../failure-prevention/pouring/what-can-go-wrong.md) and
  [how to prevent](../../../failure-prevention/pouring/how-to-prevent.md).

## Words used on this page

| Word | Meaning |
|---|---|
| **Source** | the tube poured **from**: the full tube. Arm B holds it and tips it |
| **Receiver** | the tube poured **into**: the target tube, empty at the start. Arm A holds it still |
| **Lip** | the point on the source's rim nearest the receiver, where the balls leave |
| **Tilt** | how far the source is tipped: 0 degrees is upright, 90 is lying flat |
| **Level** | how full the receiver is, as a % of its height. The target is 50% |
| **Window** | 48 to 52%: the level counts as right inside it (3 balls each way on a medium tube, 4 on a large one) |
| **Simulator's truth** | numbers only the simulator knows, such as the exact ball count. A real robot would not have them |

---

## Part 1: What v1 is made of

### The simulator, the arms and the "liquid"

- **Simulator:** MuJoCo, a physics simulator (version 3.17 in the lock files; the pixi files ask for 3.3 or
  newer), with Python 3.12.
- **Arms:** two **UR5e** arms (Universal Robots), facing each other across the table, 0.9 m apart. Arm A (arm 2)
  holds the receiver; Arm B (arm 1) holds the source.
- **Gripper:** a **Robotiq 2F-85** two-finger gripper on each arm. Its rubber pads have friction **1.2** (see
  Part 2). In the simulation each pad presses with only about 3 N; a real 2F-85 presses with at least 20 N.
- **Tubes:** glass test tubes, 25 mm across, 100, 150 and 200 mm tall (small, medium, large). Three sources
  (60 to 90% full) and three empty receivers, in three racks of 10 cells each.
- **The "liquid":** balls **7 mm across**, with no friction, so they slide freely. 1 ml weighs 1 g, as water does.
  Why 7 mm: with 5 mm balls a tube needed about 2,000 of them, and the simulation ran 25 times slower than real
  time. Because the balls can be counted, the level and every spilled ball can be measured exactly.
- **The balls are not water.** They only start to flow at **81 to 88 degrees** of tilt, whatever the tube or the
  starting level (real water in a 90% full tube would start at about 55 degrees). At a fixed tilt the flow stops
  by itself. A 50% receiver holds 74 balls (medium) or 103 balls (large).

### The cameras

| Camera | Where | Used for |
|---|---|---|
| **Overhead** (colour + depth) | 1.2 m above the table, looking straight down | finding the racks and tubes (Step 0) |
| **Front** | the long side of the table, where a person would stand | people watching only |
| **Wrist** (one per arm) | on each arm's wrist, looking along the fingers | close views while picking: is there liquid in a tube, which way can the fingers go in. Arm B's is also an input of the learned pours |
| **Pour** | fixed, 1.2 m from the pouring point, level with the receiver, narrow lens | reading the receiver's level during the pour (Step 2) |

### The steps, and what each uses

Each step has its own Python environment, set up with **pixi**. The networks use **PyTorch**.

| Step | What it does | Model or library |
|---|---|---|
| **0** Detect | finds every rack and tube from the overhead picture; the depth picture gives where each stands | **YOLO11-seg** (Ultralytics), used by later steps; a **custom CNN** was trained on the same pictures to compare (about level) |
| **0.1** Size, liquid, roles | tube size from its rim height; liquid or not from the wrist camera looking down into each tube; which rack is which | plain rules (built in Step 1b) |
| **1** Grasp | where the fingers close on a tube, from the side, and at what height | a **grasp network** (PyTorch, GR-ConvNet style) on a depth close-up: 24 directions at 3 grip heights |
| **1b** Pick and carry | both arms pick a matching pair and meet at the pouring point, 35 cm above the middle of the table | **one coordinator program** runs both arms, with its own inverse kinematics (working out joint angles from where the hand must go) and collision checks in MuJoCo. No motion-planning library such as MoveIt |
| **2** Pour | Arm B tips the source until the receiver is 50% full | a **programmed pour**, plus a **level CNN** (custom, 0.86 million weights) reading the pour camera. A rule and ResNet-18 were compared |
| **2b** Learned pour | a network moves Arm B itself, copying Step 2's programmed pour | **ACT** and a simpler **CNN + MLP** (imitation learning) |
| **3** to **5** Put back, check | source back in its own cell, receiver into the destination rack, then the check | programmed moves, reusing Step 1b's checks |

---

## Part 2: What v1 does to prevent failures

The groups are the ones in the general
[what can go wrong](../../../failure-prevention/pouring/what-can-go-wrong.md) page.

### 1. The target tube (the receiver)

| What v1 does | Effect |
|---|---|
| Step 0 finds every tube; the wrist camera looks down into each one, and only an **empty** tube is used as a receiver | |
| The receiver is always the **same size** as its source, and every source starts 60 to 90% full | one pour always fits, and there is always enough to reach 50% |
| Arm A holds the receiver **still at a fixed pouring point** the whole time | in Step 1b's successful runs the rim was 1.1 mm from its place (median), at most 1.9 mm |
| The lip is aimed at the receiver's **rim**, not its base. The receiver leans a few degrees in Arm A's fingers, so its rim is about 5 mm to the side of its base | one test scene: **15 of 90 balls spilled → 0** |

### 2. Holding and moving the tubes

| What v1 does | Effect |
|---|---|
| Both tubes are held **from the side**, so both openings stay free for the pour | a grip from above covered the opening: picking worked, pouring could not |
| **Pad friction 1.2** (was 0.6 to 0.7). The tube was held at a few tiny contact points, and the lightest one let go first when tilted; squeezing harder did not help | on 20 new scenes, Step 1b: **41 → 54 of 60** runs; tubes lost (or 20 mm or more out of place) **11 → 0**; balls lost **613 → 0** |
| Fingers open only **35 mm** before going in (tube: 25 mm), and close to 4 mm under the tube's width | they fit between neighbouring tubes, 36 mm apart |
| The pair is **chosen before anything moves**: the grasp network and a whole-arm check must both pass for both tubes, or another size is taken | a boxed-in tube is skipped before either arm moves |
| The **whole carry is planned before choosing a grasp**, on a copy of the simulation | large tubes: 0 → 7 of 12 runs |
| **Every move is checked for collisions before it is made**, every 5 mm: nothing touched (5 mm margin), the arm never folds onto itself, no sudden joint swings, closing fingers keep 2 cm from other tubes | Step 1b version 2: no run where an arm touched anything but its own tube (version 1: 4 of 30) |
| **One arm moves at a time.** Each arm takes the tube on its own side. If only the other arm is in the way, it waits (up to 8 s) | with both moving at once, the arms touched in testing |
| **Gentle carrying:** 0.12 m/s with a tube, 0.05 m/s near a tube, every joint at most 0.8 rad/s, smooth starts and stops | not measured on its own |

### 3. Lining up the lip over the opening

| What v1 does | Effect |
|---|---|
| The lip goes **15 mm from the receiver's centre and 20 mm above its rim**, not the centre of the opening: the balls leave the lip moving sideways | on the bench: 7 mm out spills 38%, 15 mm spills 1%, 16 to 18 mm spills 0% |
| The rims **do not touch**: below about 20 mm the two grippers would hit each other | |
| Arm B moves in **already tipped to 78 degrees** (no balls flow yet), then straight down to the lip position. The path is checked for collisions first | no balls leave before the lip is in place |

### 4. While tilting

| What v1 does | Effect |
|---|---|
| **Follow the tube in the fingers.** A full large tube turns up to 19 degrees in Arm B's fingers as it tips. Every 10 ms the pour reads where the tube sits and aims with that (taking in 10% of each change, so it does not chase the balls' shaking) | one test scene: **106 of 146 balls spilled → 0**, lip within 0.1 mm |
| **Find the flow slowly:** tip at 2 degrees a second until the first balls land | no sudden rush of balls |
| **Pour slowly:** then 0.7 degrees a second | |
| **Pad friction 1.2** (above) keeps the tube from slipping past 60 to 80 degrees | 6 real-arm pours: all slipped before; after, all poured with 0 to 1 ball spilled |

### 5. Knowing how much has gone in

| What v1 does | Effect |
|---|---|
| The **pour camera** was chosen out of **576 places** (62 passed). From the front, Arm A's own wrist hides the receiver | the chosen place saw the receiver's 35 to 60% band in every pose of 19 runs; no arm came within about 75 cm; about 0.6 mm per pixel (front camera: 2.4) |
| The **level CNN** reads 3 pictures 0.1 s apart and gives the level, the flow, and the balls still falling | level error about 1 point; flow about 6 times more accurate than the rule |
| **CNN, not a rule:** a rule that finds blue pixels was fooled by the source's own balls as the source swung in above the receiver (an early version read 100% in every test pour). Even fixed, it can read far off | CNN's worst reading 4.1 points, the fixed rule's 29 |
| "First balls landed" only when the CNN reads **2%** (an empty tube reads about 0.8%) | |
| The reading used for a top-up is the **average of the last 5 readings** (0.5 s), after the balls settle | |
| **Top-ups:** after settling for 1 s, if short by more than 2 points, tip back to 2 degrees before where it stopped and pour again, at most 3 times | |

Result with the CNN alone (no scale): **12 of 17** test pours in the window, 2 balls spilled. With the true count
(a perfect scale): 17 of 17.

### 6. Stopping

| What v1 does | Effect |
|---|---|
| **Tip back early:** start when level + flow x **0.6 s** reaches 50%, because the balls already falling, and those that leave while tipping back, still land | a rule that counted only the balls in the air overshot 15 times in 17 |
| **Tip back fast:** at 40 degrees a second, to 70 degrees (no flow below about 81) | |
| **Fixed limits:** the pour stops with a reason after 90 s, or if Arm B cannot reach a pose, or if the way in would touch Arm A | programmed pour (true count): 227 of 236 in the window; nothing spilled in 217 |

Drops, and liquid running down the outside of the tube, cannot happen with balls.

### 7. The arm stops in the middle of the pour

v1 has no safety stop, so it does nothing here yet. Only two things help by chance: with these balls the flow
stops by itself at a fixed tilt (real water would not), and the pour ends after 90 s. This is failure 7 in the
[plan](../failure-recovery/plan.md).

### Putting the tubes back (Step 3)

| What v1 does | Effect |
|---|---|
| The source goes **straight up 6 cm** while still tipped at 70 degrees, then back the way it came in | before, the hand jumped into Arm A's hand and once knocked the source out |
| Every move is planned **for the tube, not the hand**: the tube is made straight just above its cell (it can lean 1 to 8 degrees after the pour; a cell has 2.5 mm to spare each side) | |
| Slow into the cell (4 cm/s), let go 4 mm above its floor, back away **the way the fingers point** | before, the palm pushed a receiver over and dragged its rack 19 mm |
| All nine moves are planned and checked before moving, and each again just before it is made | 6 of 6 scenes: both tubes back, 0 balls lost, nothing bumped |

### The learned pours (Step 2b)

ACT and the CNN + MLP move Arm B themselves. The only code left in their loop is a **safety check**: it refuses
a move that would put Arm B or its tube into Arm A or the receiver, and limits how far a joint may move in one
0.1 s step. It refused 336 of ACT's moves and 25 of the CNN + MLP's over 6 scenes. Whole runs: 1 of 6 each
(programmed pour with the CNN: 4 of 6). The rest of this page is about the programmed pour.

### Where v1 uses the simulator's truth

These are honest shortcuts. A real robot would need a sensor or a model for each.

| What | Used by | A real robot would use |
|---|---|---|
| The **true ball count**, like a perfect scale | the programmed pour that made the CNN's training pictures (the CNN pour itself reads only the camera) | a scale under the receiver, or the camera alone |
| Where the **source sits in Arm B's fingers** | the pour (following the tube), the put-back | a tube-in-fingers model on the wrist camera |
| Where the **receiver's rim** is | the pour's aim | a model that finds the rim and the lip in the picture |
| **Which body** an arm holds | collision checks (Steps 1b, 3); matching the picked tube (Step 3) | the robot remembers what it picked |
| Positions of the arms and tubes | the learned pours' safety check | the arms' own joint readings and the cameras |

The Step 5 check also counts balls in the simulator, but it only grades the run; the arms never see it.

---

## Part 3: What Phase 1 adds to prevention

Phase 1 is the first part of the failure work (`step-4-failure-recovery/`, the [plan](../failure-recovery/plan.md)).
Most of it is recovery. These parts are prevention, because the pour simply goes on as normal:

| What Phase 1 adds | What it stops |
|---|---|
| A **tray** on the table under the pouring point | balls that miss the receiver land in the tray, not on the table or in the racks |
| A **maximum fill** of 80%, checked all through every pour, whatever the reading says | the receiver is never filled past 80%, even when the reading is wrong or the stop comes late |
| **Never pour blind:** if the pour camera stops sending pictures, the rest of the pour uses the scale alone, at half speed | pouring on with no idea of the level |
| After the source is picked again, the **way in comes a few mm higher** if Step 2's height would touch Arm A's fingers | Arm B's gripper hitting Arm A's on the way in |

**Phase 2 so far** ([tube in the fingers](../failure-recovery/phase-2/tube-in-fingers/tube-in-fingers.md)):

| What Phase 2 found | What it means for prevention |
|---|---|
| Medium tubes pour as well **without** reading the tube's true place in the fingers (6 of 7 in 48 to 52%, none spilled; 7 of 7 with it) | the "source in Arm B's fingers" shortcut below is not needed for medium tubes |
| The **normal pattern**: the arm angle at which the first ball comes, for each fill (92° at 10% full to 85° at 80%) | a pour knows how far to tip before anything should flow |
| **Large tubes** held 3 cm below the rim turn 14 to 37° once half full, without the shortcut | to prevent it: grip lower, or pads with grip against turning (as v3). Not done |

What is recovery in Phase 1 (on the [failure recovery](../failure-recovery/phase-1/phase-1.md) page): making each
of the 8 failures happen on purpose; the watchers that notice them; the boss and its rule book; making it safe;
lining up again; gripping and picking again; pouring extra balls off into the waste beaker; the check rack for
tubes with a problem; and what happens after a safety stop.

---

## Part 4: What v1 does not prevent

| Gap | What can happen | Plan failure |
|---|---|---|
| **No check of the grip after picking**, and a failed pick is not retried | the arm cannot notice its fingers are empty | 4, 8 |
| **No scale.** The CNN is the only measurement; its final reading is off by about 1 point on average, up to 2.4 | too much or too little: 12 of 17 pours in the window, 4 of 6 whole runs | 1, 2 |
| **No maximum fill outside the pour's own rule** | the learned pours overfilled to 54 to 60%; one emptied the source | 1 |
| **Top-ups can overshoot**: the 0.6 s rule is tuned for the first pour | 6 of 236 programmed pours | 1 |
| **The tipping is not checked for collisions**, only the way in | with medium tubes the two grippers end the pour touching lightly (under 0.1 mm) | 5 |
| **Tube-in-fingers and rim from the simulator** | a real turn or shift would not be seen | 4, 5 |
| **Nothing watches for a spill** during the pour (no tray, no spill reading) | a spill is found only by the final count | 3 |
| **No check that the pour camera works** | a frozen or black picture would be read as a level | 6 |
| **No safety stop handling** | an arm stopped while tipped | 7 |
| **Fingers pass neighbouring tubes with almost no room** | 5 of 60 Step 1b runs touched, or nearly touched, a neighbour | before the pour |
| **Tubes are carried over other tubes** (4 cm above the tallest rim) | a spill would land on them | before / after the pour |
| **Small tubes** are not covered | Step 1b falls back to another size | |

Phase 1 closes some of these with prevention (Part 3); the rest are what the failure recovery work covers:
making each failure happen on purpose, noticing it, and fixing it. See [plan.md](../failure-recovery/plan.md) (the 8 failures and the phases) and [failure recovery](../failure-recovery/phase-1/phase-1.md).
