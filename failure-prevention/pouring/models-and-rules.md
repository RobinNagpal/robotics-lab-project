# Pouring: which parts are models, and which are fixed rules

This is a plan. Nothing is built yet. The failures are in [what can go wrong](what-can-go-wrong.md). The ideas
for stopping them are in [how to prevent](how-to-prevent.md). This page says **what does each job**: a fixed rule,
a vision model, a learned model, or a sensor.

## In short

- **Fixed rules** handle everything where a mistake cannot be allowed: limits (fill at most 80%, never tilt past a
  set angle) and simple "if this, then do that" instructions (if a slip starts, squeeze a little harder).
- **Vision models** find the containers and measure where they are, how they stand and how they sit in the fingers.
- **Learned models** do the things a fixed rule cannot do well: read how full a container is from a picture, feel
  a slip starting, and control the tilt while pouring.
- **Sensors** give numbers directly, with no model: the weighing scale, the touch sensors, the finger opening.
- **The models only measure, or move the arm. The rules decide.** As in the moving-racks plan, one fixed program
  (the boss) reads all the measurements and decides what happens next.
- This page covers only **prevention**: the parts that make the pour go right. The parts that notice a failure,
  and what the boss does then, are in
  [failure recovery: who watches and decides](../../failure-recovery/pouring/solutions/who-watches-and-decides.md).
  Many of the same models and sensors are used in both.

## The four kinds of part

| Kind | What it is | Learns? | Example |
|---|---|---|---|
| **Fixed rule** | A number or an "if this, then that" written in the program | No | "Never fill past 80%." "If the container turns more than 5°, turn it back up." |
| **Vision model** | Reads the camera picture: finds things and measures them | Some are trained, some work without training | Finds the target container and how much it leans |
| **Learned model** | Trained on many examples, in the simulation | Yes | Reads the liquid level from a picture |
| **Sensor** | A device that gives a number | No | The scale gives the weight in grams |

## The cameras and sensors we need

| Part | Where | What it gives |
|---|---|---|
| **Overhead camera** (with depth) | Fixed above the bench | Where every container is, and whether it stands straight |
| **Pour camera** | Fixed, low, at the side of the pouring place | A side view of the target container: the liquid level |
| **Wrist camera** (with depth) | On the gripper | The held container in the fingers, its edge, and the opening below it |
| **Weighing scale** | Under the target container | How much liquid has gone in, in grams |
| **Touch sensors** | On the inside of the fingers | A picture of how the container presses on the finger: shows a slip starting |
| **Finger opening** | Inside the gripper | How far apart the fingers are |
| **Tray with a leak sensor** | Under the pouring place | A signal as soon as liquid touches the tray (used by failure recovery) |

**About the arm's own force sensor:** it is too rough to feel a small amount of liquid leaving a tube. We use the
scale for the amount, not the arm.

## Step by step

### Step 1: before picking anything

| Check | Done by | Kind |
|---|---|---|
| Find both containers and where they are | **SAM 3 + depth** (no training, exact), or **YOLO** trained on simulation pictures (faster). The same models as in the moving-racks plan | Vision model |
| Is the target container straight? | The vision model measures its tilt. **Rule:** more than about 3° → do not pour | Vision model + rule |
| Is it the right container? | Barcode or label reader, or its place in the map | Normal program (not learned) |
| Is the lid off? | **YOLO** trained to sort "lid on / lid off" | Vision model |
| Is the target container empty? | **Level model** (see step 5) reads the level. The scale should show the empty weight | Learned model + sensor |
| Is it big enough? | **Rule:** planned amount must be at most 80% of what it holds. Sizes come from a table of container types | Rule |
| Does the held container have enough? | **Level model** reads its level. **Rule:** enough for the plan, plus a little extra | Learned model + rule |

**Rule:** if any check fails, do not pour. Report which check failed.

### Step 2: picking up and carrying

| Job | Done by | Kind |
|---|---|---|
| Where to grip | A table: grip height and side for each container type. The program works out the movement from the container's location | Rule + program |
| Is it held right? | **Tube-in-fingers model** on the wrist camera: a keypoint model (for example YOLO's pose version) finds the container's bottom and top edge, and measures how far it sticks out and how much it tilts. The same model as in the moving-racks plan | Vision model |
| Did the fingers close too far? | Finger opening | Sensor |
| Decide | **Rule:** moved more than about 2 mm, or tilted more than about 3°, compared with the plan → put it down and pick it again (at most 2 times) | Rule |
| Carry gently | The program limits speed and how fast the speed changes, and smooths the movement so the liquid does not rock | Program + fixed limits |
| Do not pass over other containers | The program plans the path around the containers in the map | Program |

### Step 3: lining up

| Job | Done by | Kind |
|---|---|---|
| Has the target container moved? | Look again with **YOLO** or **SAM 3** | Vision model |
| Where is the edge, and where is the opening? | A **keypoint model** on the wrist camera finds the edge of the held container and the ring of the opening | Vision model |
| Move the edge over the opening | The program moves the arm, measuring the gap again after each small move | Program |
| Decide | **Rule:** start tilting only when the edge is within about 2 mm of the planned point and at the planned height | Rule |
| Thin target container? | **Rule:** from the container table: use a funnel, or a container with a spout | Rule |

### Step 4: tilting and pouring

This is the step where a learned model helps most, because every pour is a bit different.

| Job | Done by | Kind |
|---|---|---|
| Control the tilt | **Pouring model** (see below) | Learned model, with a program as the first version |
| Has liquid started coming out? | The level model sees the level rise, or the scale weight rises | Learned model + sensor |
| Is the container starting to slip? | **Slip model**: a small network that reads the touch sensors' pictures and says "slip starting", a moment before it really slips | Learned model + sensor |
| Keep the edge over the opening | Keypoint model (from step 3) measures the gap all the time. The program moves the arm a little to follow | Vision model + program |
| Decide | **Rules:** see below | Rules |

**The rules during the pour:**

- **Slip starting** → squeeze a little harder, but never past the maximum squeeze for that container.
- **The edge drifts a little** (less than about 3 mm) → move the arm a little to follow.
- **The level model is unsure, or cannot see** (for example the arm is in front of the pour camera) → pour more
  slowly, and use the scale alone.
- **Fixed limits, always:** never tilt past a maximum angle, never tilt faster than a maximum speed.

Bigger problems (the container turns in the fingers, the edge moves too far, the scale also fails) stop the pour.
They are in [failure recovery](../../failure-recovery/pouring/solutions/rules-and-fixes.md).

**The pouring model.** Two ways to build it:

1. **A program first.** Tilt slowly until liquid comes out. Then tilt a little more if the flow is too slow, and a
   little less if it is too fast. Slow down near the target (step 5). This works, and it is easy to check.
2. **Then a learned model**, trained on the program's pours in the simulation (it learns by copying them, like
   ACT), or by trial and error. It sees the level, the flow, the tilt angle and the pour camera picture, and it
   gives the next tilt. It can learn to handle different liquids and containers better than a fixed program.

We build the program first, then train the learned model and compare the two on the same test pours. **The
fixed limits and the rules above stay outside the model** in both cases: the boss checks every move before it
reaches the arm, exactly as in the moving-racks plan.

### Step 5: knowing how much

| Job | Done by | Kind |
|---|---|---|
| How full is the target container? | **Level model**: a small network (CNN) that reads the pour camera picture and gives the level, how fast it rises, and how sure it is. Trained on simulation pictures with changing light, liquid colours and container types | Learned model |
| How much has gone in? | Weighing scale | Sensor |
| Wait for a steady reading | **Rule:** the scale jumps while liquid lands on it. Use its number only after it stays steady for about a second | Rule |
| Do the two agree? | **Rule:** if the camera and the scale disagree by more than a set amount → slow down. If it gets worse, that is failure recovery | Rule |
| Slow down | **Rule:** when the amount is within about 20% of the target → tell the pouring model to slow down | Rule |
| Stop | **Rule:** stop at about 95% of the target. Wait. Then top up in small amounts | Rule |
| Never too much | **Rule:** never past the target, and never past 80% of what the container holds, whatever the readings say | Rule |

**Why the level model measures and a rule decides "slow down":** the model only says "the level is at 42%". The
rule says "close to the target, slow down". This way the numbers can be checked and changed without training
again. A learned model can also be trained to guess **how much will still come out after stopping**. That is a
good later addition, but the rule stays as the last check.

### Step 6: stopping

| Job | Done by | Kind |
|---|---|---|
| Turn back up quickly | **Rule:** one fast turn back, not a slow one | Rule |
| Pour speed not too slow | **Rule:** a minimum flow speed, so liquid does not run down the outside | Rule |
| Wait for the last drop | **Rule:** wait about 2 seconds above the opening | Rule |
| Remove a hanging drop | A fixed movement: touch the edge gently to the inside wall of the target container | Program |
| Is a drop still hanging? | Optional: a small vision model on the wrist camera sorts "drop / no drop" | Vision model |
| Move away | The program plans a path that does not pass over other containers | Program |

### Step 7: putting the held container back

| Job | Done by | Kind |
|---|---|---|
| Carry it back gently | The same speed limits as in step 2 | Program + fixed limits |

The checks after the pour (final amount, any spill, is the container put back right) are in
[failure recovery](../../failure-recovery/pouring/solutions/who-watches-and-decides.md).

## Everything in one place

### The fixed rules

All values are examples. The real values must be measured.

| Rule | Example value |
|---|---|
| Maximum fill of any container | 80% |
| Maximum lean of the target container | 3° |
| Grip check: maximum shift / tilt after picking | 2 mm / 3° |
| Tries to pick again | 2 |
| Maximum carrying speed and speed change | Set per container type |
| Lining up: maximum gap before tilting | 2 mm |
| During the pour: edge drifts → arm follows | Less than 3 mm |
| Maximum tilt angle and tilt speed | Set per container type |
| Maximum squeeze | Set per container type |
| Scale: steady before reading | 1 second |
| Camera and scale must agree within | A set amount |
| Slow down when within | 20% of the target |
| Stop at | 95% of the target, then top up |
| Minimum flow speed (no running down the outside) | Set per container type |
| Wait for the last drop | 2 seconds |
| Any failed check before pouring | Do not pour |

### The models

| Model | What it does | Kind | New, or from moving racks? |
|---|---|---|---|
| SAM 3 + depth, or YOLO | Finds the containers, where they are, how they stand | Vision model | From moving racks |
| YOLO "lid on / off" | Checks the lid | Vision model | New |
| Tube-in-fingers model | Measures how the container sits in the fingers | Vision model (keypoints) | From moving racks |
| Edge-and-opening model | Finds the edge of the held container and the opening | Vision model (keypoints) | New |
| **Level model** | Reads the liquid level and how fast it rises | Learned model (small CNN) | New: the most important one |
| **Slip model** | Feels a slip starting from the touch sensors | Learned model | New |
| **Pouring model** | Controls the tilt | Program first, then a learned model | New |
| Drop check | Sees a drop hanging on the edge | Vision model | New, optional |

Failure recovery uses several of these same models as **watchers** (the level model, the tube-in-fingers model,
the edge-and-opening model), plus the placing check from moving racks.

### The sensors

Weighing scale, touch sensors, finger opening, and the depth in the overhead and wrist cameras. The leak sensor in
the tray is used by failure recovery.

## Why this split

- **Rules where a mistake cannot be allowed.** A limit like "never past 80%" must hold every time. A model can be
  wrong exactly when it meets something new, so it must not be the last line.
- **Models where the world must be read.** No fixed rule can read a liquid level from a picture, or feel a slip
  starting. That needs a trained model.
- **A learned model for the pour itself,** because liquids and containers differ. But it is always inside the
  rules: it moves the arm only when the boss lets it.
