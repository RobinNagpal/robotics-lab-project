# Who watches, and who decides

This is a plan. Nothing is built yet. The failures it deals with are in [failures](../failures.md). The rules and
the fix for each failure are in [rules and fixes](rules-and-fixes.md).

## In short

- The **insertion model** puts the tube in the hole.
- Small helpers, called **watchers**, check if something is wrong. Some are simple counts. Some are small learned
  models.
- One **boss**, called the **supervisor**, listens to the watchers and decides what to do.
- **The boss is not a learned model.** It is a decider: a normal program with a fixed table of rules.
- Nobody tells the insertion model "you failed". The boss simply stops it, and later starts it again.
- **When in doubt, the boss stops everything.** It never guesses.

## The cameras

Two cameras. Both are *depth cameras*: for every pixel they also give the distance, so they can measure heights.

| Camera | Where it is | What it sees | Who uses it |
|---|---|---|---|
| **Overhead camera** | Fixed above the bench, looking down | All the racks, all the time. But not the hole when the arm is right above it. | The vision model and map check; the before/after check |
| **Wrist camera** | Fixed on the side of the gripper, angled down past the fingers | The tube in the fingers, its tip, the hole, and the tubes next to it, up close | The tube-in-fingers check; the placing check; the before/after check |

The wrist camera moves with the gripper, so the fingers are always in the same place in its picture. This makes
its checks easier.

![Overhead camera and wrist camera](../../../failure-prevention/moving-racks/images/wrist-camera.svg)

## The parts

### 1. The insertion model

- The learned model that puts the tube into the hole.
- 50 times a second, it looks at the force, the depth and the camera, and gives one small move.
- It fixes **small** problems by itself, because it learned to:
  - the tip hits the edge of the hole: it goes up and tries again;
  - the wall pushes the tube: it moves with the push.

### 2. The force limit

- One fixed number. It is not a model. It is inside the arm itself.
- It checks the push about 1000 times a second.
- If the push is too strong, the arm stops at once and holds still. Then it tells the boss.

### 3. The watchers

- They only look. They never move the arm.
- Each one tells the boss **"OK"** or **"something is wrong"**.

| Watcher | When it works | What it asks | What it is |
|---|---|---|---|
| **"Not normal" detector** | While the tube goes in | Does this look like a normal insertion? | New learned model, reads numbers |
| **Tube-in-fingers check** | From picking until letting go | Did the tube slip or tilt in the fingers? | New learned model, wrist camera |
| **Placing check** | After the tube is let go | Is the tube fully down and straight? | New learned model, wrist camera |
| **Before/after check** | Before going in, and after letting go | Did the tubes next to it move? Did anything spill? | Uses the same model as the tube-in-fingers check, plus a simple picture compare |
| **Map check** | Before and after placing | Is this the right slot, in the right rack? | The vision model we already planned, plus a simple compare with the map |
| **Timer** | While the tube goes in | Is this taking too long? | Simple count |
| **Try counter** | All the time | How many tries so far, for this tube? | Simple count |

The new learned models are described below.

### 4. The boss (supervisor)

A decider, not a model. Described in its own section below.

## The new watcher models

### "Not normal" detector

- **What it looks at:** numbers, not pictures. The force (3 pushes and 3 twists), the depth, the rack's speed,
  the hand's speed, and the insertion model's moves. It looks at the last half second, which is 25 readings.
- **What kind of model:** a small neural network that learns to **copy back** what it is given:
  - it squeezes the last half second into a few numbers, then tries to rebuild the half second from them;
  - it learns this only from **good** insertions, so it gets good at rebuilding only good ones;
  - when something strange happens, it rebuilds it badly;
  - **how badly** it rebuilds is the "strangeness score".
  - This kind of model is called an *autoencoder*.
- **How it learns:** from thousands of good insertions in the simulation (the insertion model's successful
  tries). Later, also from good insertions on the real robot.
- **What it says:** a strangeness score, 50 times a second.
- **When it raises the alarm:** when the score is above a set line for several readings in a row (for example 5
  readings, which is 0.1 s). One noisy reading is not enough.
- **Where the line is set:** high enough that on good insertions it almost never raises the alarm.
- **Why it is useful:** it does not need to know what the problem is. Anything unlike a good insertion is caught,
  even a problem nobody thought of.

### Tube-in-fingers check

- **What it looks at:** the wrist camera's picture.
- **What kind of model:** a small vision model that finds **points** in the picture: the tube's tip and the tube's
  top edge. (A *keypoint* model, for example YOLO's pose version.) From these points and the depth, it measures:
  - how far the tube sticks out below the fingers (in mm);
  - how much the tube is tilted (in degrees).
- **How it learns:** from simulation pictures, where the true tube position is known. Light, colours and tube
  types change at random, so it also works on the real robot.
- **What it says:** "OK", or "the tube moved by X mm" or "the tube tilted by X degrees", compared with just after
  picking.
- **When it raises the alarm:** when the tube moved more than about 2 mm, or tilted more than a few degrees.
- **Two simple helpers, no model needed:**
  - **the finger opening:** if the fingers closed further, the tube slipped out or is held badly;
  - **the tube's weight:** after lifting, the force sensor should feel the tube's weight. If not, there is no
    tube.

### Placing check

- **When it works:** after letting go, the arm goes up about 5 cm and the wrist camera looks down at the slot.
- **What kind of model:** a small vision model that **sorts** the picture into one of four answers:
  - fully down;
  - too high;
  - leaning;
  - not there.

  (A *classifier*.) The depth camera also measures the height of the tube's top and compares it with the tubes
  next to it. Same tubes should have the same height.
- **How it learns:** from simulation pictures of all four answers.
- **What it says:** one of the four answers, and how sure it is.
- **One more clue, from the insertion:** did the force sensor feel the bottom at the right depth?

### Before/after check

- **When it works:** one picture before the tube goes in (while lining up), one after the arm goes up.
- **How it works:**
  - The rack may have moved between the two pictures. So first, both pictures are lined up using the rack's
    location.
  - Then, for each tube next to the slot, the same point-finding model as the tube-in-fingers check measures its
    top and its tilt. If a top moved or tilted, that tube was knocked.
  - A simple picture compare looks for anything **new** on the rack: drops of liquid, or a tube lying down.
- **What it says:** "OK", or "tube in slot X moved", or "something new on the rack".

## The boss: a decider, not a model

### What it is

- A normal program. It does not learn. It follows a fixed **table of rules**.
- It is the only part that decides. The watchers only report. The models only move the arm when the boss lets
  them.

### How it gets the watchers' values

Every watcher sends the boss short messages, like this:

```
from:      placing check
says:      wrong
what:      tube too high, by 4 mm
how sure:  0.9
time:      12:04:31.250
```

- **Fast watchers** (the "not normal" detector, the tube-in-fingers check) send a message all the time, many
  times a second, even when everything is OK.
- **After-step watchers** (placing, before/after, map) send one message after each check.
- **The force limit** sends a message when it stops the arm.

**"I am alive".** A fast watcher that stops sending is treated as **wrong**. Maybe its camera froze, or its
program crashed. The boss never assumes "no news is good news".

### How it knows what is happening

The boss always knows **which step** the robot is in:

```
picking → lifting → moving → lining up → going in → letting go → checking → done
```

The same message means different things in different steps. For example, "no tube weight":

- just after lifting: the pick failed;
- while moving: the tube fell;
- after letting go: normal, the tube is in the rack.

### How it decides

It looks up **the current step and the message** in its table. Some rows of the table:

| Step | Message | What the boss does |
|---|---|---|
| Any | A person in the work area | Stop everything (safety function) |
| Any | Spill, or broken tube | Stop everything |
| Any | A watcher went quiet, or gave numbers that cannot be true | Stop everything |
| Any | The force limit stopped the arm | Hold still, then free the tube (case A below) |
| Any | The try counter for this tube is full | Put the tube aside, carry on with the next one |
| Lifting | No tube weight | Look in the slot, pick again |
| Moving | Tube weight gone | The tube fell: look for it |
| Going in | "Not normal" | Hold still, go up, try again |
| Going in | The tube slipped in the fingers | Hold still, go up, put the tube down, grip it again |
| Going in | Timer: too long | Go up, try again |
| Checking | Too high, or leaning | Pick it again and place it again |
| Checking | A tube next to it moved | Fix that tube (see [rules and fixes](rules-and-fixes.md)) |
| Before placing | The map does not match | Look again. Still wrong: stop everything |
| **Any** | **Anything not in this table** | **Stop everything** |

**Order of importance.** If two messages come at the same time, the boss does the **stronger** action. For
example, "try again" and "stop everything" means stop everything. Safety comes first, then the hard lines, then
problems with one tube.

### How it acts

It does one of three things:

- **Its own simple moves:** hold still, go soft sideways, go up slowly, go to the safe home position.
- **Start a skill as a new job:** "pick the tube in slot 3", or "place this tube in slot 3". The pick and insertion
  models do the moving.
- **Stop everything and call a person:** the warning light turns red, and a message goes to a person (see
  [general solutions](../../general-solutions.md)).

## How the boss stops the insertion model

Every move from the insertion model goes **through the boss** before it reaches the arm:

```
 Insertion model ──move──▶ ┌────────┐ ──move──▶ Arm
                           │  Boss  │
 Watchers ── messages ───▶ │        │ ◀── force limit
                           └────────┘
```

- **All OK:** the boss passes each move to the arm. The insertion model drives.
- **Something is wrong:** the boss stops passing the moves on. Instead, it sends its own simple moves: hold still,
  go soft, go up slowly.

**It is like a driving lesson.** The learner drives. The teacher has a second brake. When something goes wrong,
the teacher does not explain anything. The teacher presses the brake and takes over. Later the teacher says "OK,
try again from here".

**Why the insertion model does not need a message:**

- It does not remember much. Each time, it only looks at what is happening right now.
- **To stop it:** the boss just ignores its moves.
- **To try again:** the boss starts it again from where the tube is now. The model does not know it is a second
  try. It just sees a tube above a hole, and does its job.
- **The boss counts the tries,** not the model.

**One thing training must include:** the insertion model must practise starting from strange positions: the tube
half in the hole, a little tilted, or just pulled back. Otherwise, starting again from there would be new to it.

## Case A: something goes wrong while the tube is going in

Example: the tube is 1 cm in the hole, and the rack jerks hard.

| Step | What happens | Who acts |
|---|---|---|
| 1 | The rack jerks. The wall pushes the tube. | The insertion model moves with the push. This is its normal job. |
| 2 | The push keeps growing. This does not look like any good insertion. | The "not normal" detector sends "wrong". |
| 3 | The boss looks up "going in" + "not normal": hold still. It stops passing the insertion model's moves on. | Boss: the arm holds still. |
| 4 | The arm goes soft sideways, so it moves with the rack. It waits for the rack to stop. Then it goes up slowly. | Boss, with its own simple moves |
| 5 | The tube is free, above the hole. This was try 1 of 2. | Boss decides: try again |
| 6 | The insertion model starts again from here. | Insertion model drives again |

If the push gets too strong at step 2, the force limit stops the arm even faster. Then steps 3 to 6 are the same.

**Who handles what:**

- **Small problems** (the tip hits the edge, the wall pushes): the insertion model handles them itself.
- **Big problems:** a watcher or the force limit sees them, and the boss takes over. A model cannot be trusted to
  judge something it has never seen.

## Case B: everything looked fine, then a check finds a problem

Example: the insertion model felt the bottom, opened the fingers and went up. It thinks it is done.

| Step | What happens | Who acts |
|---|---|---|
| 1 | Fingers open, arm goes up: "done". | Insertion model |
| 2 | The tube's top is 4 mm higher than the tubes next to it. | Placing check: "wrong: too high" |
| 3 | The boss looks up "checking" + "too high": pick it again and place it again. | Boss |
| 4 | The arm grips the tube from the top and lifts it a little. | Pick |
| 5 | Placing starts again, like a normal new job. | Insertion model |
| 6 | Check again: OK. | Placing check |
| 7 | If it is still wrong, the try counter is full: put the tube aside, and carry on. | Boss |

Again, the insertion model is never told "you failed". It is only given a job.

## When the boss cannot decide

The boss can only act on what its table says. These are the cases where it does not know what to do, and what
happens then.

| Case | Example | What happens |
|---|---|---|
| **Something not in the table** | A message comes in a step where nobody expected it | The last row: **stop everything**. Never guess. |
| **Something that cannot be undone** | A watcher reports a spill or a broken tube | Stop everything, and call a person. The boss cannot fix it. |
| **Watchers disagree** | The placing check says "fully down", but the force sensor never felt the bottom | Believe the more careful one: treat it as wrong. |
| **A watcher is not sure** | The placing check says "fully down", but only 50% sure | If the next step can be undone: look again, once. If not: stop everything. |
| **The same problem keeps coming back** | 3 of the last 10 tubes had a problem | Stop everything. Something bigger is wrong. |
| **A watcher goes quiet** | The wrist camera stops sending pictures | Stop everything. |
| **The boss itself breaks** | Its program freezes | See below. |

**If the boss itself breaks:**

- The arm expects a "keep going" signal from the boss many times a second. If the signal stops, **the arm stops
  by itself** and holds still. This is called a *watchdog*.
- The force limit and the safety system (people in the work area) are **not part of the boss**. They keep
  working even if the boss breaks.

**What the boss can never catch:** something that **no watcher sees**. For example, a tube with a small crack that
still looks and feels normal. The boss only knows what the watchers tell it. This is why the "not normal" detector
and the regular map check matter: they catch problems nobody planned for. But some problems will still go
unseen.

## Can the insertion model notice its own mistakes?

- We can teach it one more thing: to **give up**. In training, giving up loses a few points, and failing loses
  many points. So it learns to give up when things look bad.
- This is a good extra, but it cannot replace the watchers. A model is often **most sure of itself exactly when
  it is wrong**, in a situation it has never seen. Something outside the model must check it.

## Why the boss is a fixed program, not a learned model

- Its choices are few and clear: hold, go up, try again, undo, put aside, stop.
- These choices decide when the robot stops and calls a person. They must be easy to predict and easy to check.
- If a learned boss made a wrong choice, nobody could say why. With a table, anyone can read why it did what it
  did.
- This is how it is done in industry.
- The learning stays where it helps most: the insertion model and the watchers.
