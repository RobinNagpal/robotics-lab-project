# The Simulation Environment: Overview

Everything in this project runs in a computer simulation of a lab bench, built with **MuJoCo** (a free physics
simulator, the same one used in our v1 and v2 projects). This page shows what is on the bench, where the
cameras are, and why we built it this way. The details are in the
[simulation environment's own docs](../../simulation-environment/README.md).

![The scene](../../simulation-environment/images/front.png)

## What is on the bench

| Object | What we used | Why |
|---|---|---|
| Robot arm | **UR5e** with a **Robotiq 2F-85** two-finger gripper, a wrist camera and a wrist force sensor | it reaches 85 cm, enough to reach into the centrifuge; it is common in real labs; v1 and v2 already use it. A small hobby arm (SO-101) reaches only about 30 cm |
| Centrifuge | the body and lid of an **Eppendorf 5430** from AutoBio (a 2025 set of simulated lab tasks), with a rotor we built: 6 holes leaning 35° | the real 5430 sells a 6-hole rotor like this one for 50 ml tubes |
| Tubes | **50 ml** tubes with orange screw caps | big enough for our "liquid" to fit and pour, and easy to see and grip |
| Liquid | many **small balls** (0.33 g each) | MuJoCo has no real liquid; balls give real weight, real pouring and real spills (as in v1) |
| Balance | a pan on a very stiff spring, with a force sensor under it, reading to 0.01 g | works like a real lab balance: it measures how hard the tube presses down |
| Racks | a sample rack and a supply rack, 8 cells each | cells far enough apart for the gripper's fingers |

## The cameras

Six cameras. Five give the robot pictures (colour, and depth: how far away each pixel is). The sixth, `front`,
is only for people and videos.

![Where each camera stands](../images/camera-map.png)

*The bench from above. Each dot is a camera, with its height. The two lines show how wide it sees.*

| | | |
|---|---|---|
| ![overhead](../../simulation-environment/images/overhead.png) | ![racks_high](../../simulation-environment/images/racks-high.png) | ![racks_low](../../simulation-environment/images/racks-low.png) |
| `overhead`: the whole bench | `racks_high`: every tube and cap, big | `racks_low`: the liquid, through the racks' open sides |
| ![rotor](../../simulation-environment/images/rotor.png) | ![wrist](../../simulation-environment/images/wrist.png) | ![front](../../simulation-environment/images/front.png) |
| `rotor`: the six holes | `wrist`: close-up while gripping | `front`: for people and videos |

**Why the two rack cameras were added.** At first there was only the overhead camera. From that high up a tube
is only about 10 pixels wide, and the orange caps hide the liquid's colour, which is how the samples are told
apart. So we added two cameras on posts at the far edge of the bench, out of the arm's reach. We tried five
places and counted how many pixels of each tube every place sees, then picked the best high one and the best
low one. Here is the same tube from each camera:

![The same tube from the three cameras](../images/same-tube.png)

*The same tube, the same size window in each picture. Overhead (left) it is tiny and the cap hides the liquid.
The high camera sees about 9 times more of it. The low camera sees the liquid itself.*

## The four jobs

Each test scene (called a **seed**) gives one of four jobs, in turn: pairs, odd one, triangle, mismatch. The
seed also picks the liquids, the amounts and which rack cells the tubes stand in. The robot never sees these
answers; only the examiner (the grading code) does. The jobs are explained in the
[problem statement](../problem-statement/problem-statement.md#the-four-jobs).

## What the robot may read

Only what a real robot could: camera pictures, its own joint angles, the wrist force sensor and the balance's
reading. Never the simulator's own record of where things are or how much they weigh.

## Things we changed along the way

- **Finger pads that resist twisting** (23 Nov). A tube held by its cap and tilted slowly turned in the
  fingers. Real rubber pads do not let that happen, so we added the missing friction
  ([Step 4](step-4-load.md)).
- **Racks fixed to the table** (30 Nov). MuJoCo stops moving objects that are at rest ("sleeping") to save
  time. A loose rack and all its tubes slept and woke as one group, and once a waking water tube flew off the
  table. Now each tube sleeps and wakes on its own ([Step 6](step-6-whole-run.md)).
- **The scene starts by settling** for 1.5 s, as a real bench is at rest before the robot starts
  ([Step 1](step-1-weigh.md)).

## Read more

- [Simulation environment README](../../simulation-environment/README.md): how to run it, the four jobs
- [How it is built, and why](../../simulation-environment/docs/simulation-environment.md): every choice, and
  the camera table
- [Objects](../../simulation-environment/docs/objects.md): sizes, weights and where each model comes from
