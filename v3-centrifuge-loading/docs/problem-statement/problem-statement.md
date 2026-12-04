# Problem Statement: Loading a Centrifuge Safely

## Where this is used

A centrifuge spins tubes very fast to separate blood, cells or chemicals. Hospitals, research labs and
universities run one many times a day. Before every run, a person has to weigh the tubes and place them so
the rotor is balanced. If they get it wrong, the machine shakes, can break, and can hurt someone.

The goal: **a robot arm does this whole job by itself**, from finding the tubes to closing the lid.

## The scene

![The scene](../../simulation-environment/images/front.png)

| Object | What it is |
|---|---|
| **Sample rack** | 2 to 4 sample tubes (50 ml, capped), each with a different coloured liquid. The amounts differ, sometimes by less than you can see |
| **Supply rack** | 2 open tubes of water and 2 empty open tubes. An empty tube becomes a **balance tube**: the robot fills it with water to match a sample that has no partner |
| **Lab balance** | reads to 0.01 g, with a holder a tube stands in, and spare caps for the balance tubes |
| **Centrifuge** | a benchtop centrifuge, lid open, with a rotor of six holes that lean 35° |
| **Robot arm** | one UR5e arm with a two-finger gripper, a camera on its wrist and a force sensor in its wrist (it feels pushes) |
| **Cameras** | six cameras around the bench: above it, on the racks, over the centrifuge, on the wrist, and one for videos ([where each one stands](../../simulation-environment/docs/simulation-environment.md#10-the-cameras)) |

The liquid is made of small balls (0.33 g each), so weight, pouring and spills are real and can be measured.
More on the scene: [simulation environment](../../simulation-environment/README.md).

## The four jobs

Each test scene gives one of four jobs. They differ in how the samples' weights relate, so the right way to
load the rotor differs. Samples that look the same can weigh differently, so only the balance can tell which
job it is.

| Job | Samples | A correct load |
|---|---|---|
| **pairs** | 2 or 4, in pairs of nearly equal weight | each pair in opposite holes |
| **odd one** | 3: a pair, plus one with no partner | the pair opposite each other; the odd one opposite a balance tube filled to its weight |
| **triangle** | 3 of nearly equal weight | all three evenly spaced, a third of a circle apart |
| **mismatch** | 2, far apart in weight | each one opposite its own balance tube |

## The workflow

```
Find  ──►  Weigh  ──►  Plan  ──►  Fill balance tubes  ──►  Load  ──►  Close lid and report
```

1. **Find** every tube in the racks and say what each one is: a sample (and its colour), water, or empty.
2. **Weigh** each sample: pick it up, stand it on the balance, read the weight, put it back.
3. **Plan** which tube goes in which hole so the rotor is balanced, and whether balance tubes are needed.
4. **Fill a balance tube** for each sample with no partner: pour water into an empty tube on the balance
   until it weighs the same as that sample, then screw a spare cap on it.
5. **Load** each tube into its hole, sliding it in along the hole's 35° slant and feeling with the wrist
   sensor that it goes in straight.
6. **Close the lid** and **report** the result, for example "Balanced: 0.08 g out".

## What counts as success

All four:

- every sample tube is in the rotor;
- the rotor is balanced: the pull of all the tubes added together is at most **1.0 g** out;
- the lid is closed and latched;
- no liquid is spilled.

The simulator checks these with the true weights and positions, which the robot never sees.

## What the arm knows at the start

A real robot work cell is set up once: the racks, the balance and the centrifuge are fixed to the bench in
measured places, and the cameras are mounted and measured. What changes every run is **the job**: which tubes
are in the racks, and what is in them. We copy that split.

![What the arm knows before it looks](../../step-0-find/docs/images/known.png)

*Marked in green: what the arm knows before it looks (the 16 rack cells, the balance's holder, the rotor's six
holes). The question marks: what it must find out.*

| Known before it starts (set up once) | Not known: found by the robot each run |
|---|---|
| Where the two racks are, so where all 16 cells are | Which cells hold a tube, and how many samples there are (2 to 4) |
| Where the balance, the centrifuge and its six holes are | What each tube is: a sample, water, or empty |
| Where each camera is | Each sample's colour |
| The arm's own shape and joints | How much each sample weighs |
| The size of a 50 ml tube and its cap | Which holes to use, and whether a balance tube is needed |

While it works, the robot senses only what a real robot could: the camera pictures, its own joint angles, the
wrist force sensor and the balance's display.

## What makes it hard

- **Decisions, not fixed steps.** The right plan depends on the weights: pairs, a triangle, or balance tubes.
  The robot has to weigh, decide, and fix the odd tube itself.
- **You cannot see the difference.** Tubes meant to pair differ by up to about half a gram; tubes that must
  not pair differ by 3 g or more. Only the balance tells.
- **Pouring to a weight.** Water must stop at the right weight, but water already falling keeps falling after
  the tube is tipped back.
- **A slanted, tight hole.** The holes lean 35° and leave less than 1 mm of room all round. The tube must go
  in straight along the hole, and the caps of neighbouring tubes are only 13 mm apart.

## Why we picked it

- The robot **makes decisions**: it weighs, plans and solves the odd-tube problem by itself.
- It is a **safety task**, so the value is easy to explain: "the robot never forgets the balance rule".

## Related work

**AutoBio** (2025), whose centrifuge model we use, has a simulated "load the centrifuge rotor" task: a UR5e
places small 1.5 ml tubes in the same model of centrifuge (an Eppendorf 5430). It does not weigh, balance or fill balance tubes. That
decision-making is what is new here. Big hospital machines load centrifuges automatically, but they are built
for that one job only.
