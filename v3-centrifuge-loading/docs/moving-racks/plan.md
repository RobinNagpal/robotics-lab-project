# Moving Racks in v3: the Plan

**Status (21 Dec 2026): built, not trained yet.** Everything below is built except the camera tracker (a
stand-in gives the rack's place with the delay and errors a camera would have). The model trains on Kaggle's
free GPU. What was built, how it was checked, and the first results with the programmed baseline:
[built.md](built.md). The code: [moving-racks/](../../moving-racks/README.md).

The general plan, written for any lab, is
[placing a tube while the rack moves](../../../failure-prevention/moving-racks/placing-while-moving.md). This page
says how we build it in v3: what v3 already has, what is missing, the steps, the data and the time.

## The problem in v3

A rack slides a few cm on the bench while the arm is putting a tube into one of its cells. In v3 this happens
in **Step 1**, when a sample goes back into its cell after weighing (and in Step 3, for the water and balance
tubes). The rotor does not move, so Step 4 stays as it is.

v3's rack makes this hard:

- The tube is 29.2 mm wide and the hole in the rack's top plate is 31 mm square: about **0.9 mm** of room on
  each side.
- The top plate is only 4 mm thick, about 5 cm above the floor plate. Once the tip is through the top plate,
  only that thin plate holds the tube sideways. The tip must still find its small seat on the floor (9.6 mm tip,
  12.4 mm seat).
- The tube is held by its cap, from above. Each cell's neighbours are 60 mm away, so the open fingers have room
  to pass them.

## What is done, and what is not

| Part | Now | What is needed |
|---|---|---|
| **Arm and sensors** | Done: UR5e, wrist force sensor (6 numbers), wrist camera, overhead colour + depth camera | Nothing |
| **Going into a tight hole, guided by force** | Done for still targets: Step 4 (75 of 75 into the rotor), Step 1 (back into its cell) | The same, but the target moves: this is the insertion model |
| **Reach**: bring the tube above the slot | Done for still targets: programmed moves to known places | **Stays programmed.** Aim at the slot's newest place every 0.1 s and follow it. A small change, no model |
| **Vision**: where the rack is | **Not done.** Step 0 is told where the racks stand. It only finds which cells hold tubes, once, at the start | A **rack tracker**: the rack's place, turn and speed, about 10 times a second, even when the arm hides part of it |
| **Racks that move** | **Built (21 Dec).** A rack can be a mocap body a script slides (`scene.build(..., moving_racks=...)`); nothing changes when unused | — |
| **Insertion model** | **Built, not trained.** Training runs on Kaggle ([built.md](built.md)) | Train it |

**The rack tracker** (not built; a stand-in is used, [built.md](built.md)) can reuse what Step 0 has: the overhead depth camera, SAM 3, and the depth fitting in
`step-0-find/pose.py`. The rack's shape is known, so the first try is a program: fit the rack's top plate in the
depth picture. A small trained network is the second option, only if the program is too slow or too far off.
The insertion training does not wait for it: in training, the model is given the rack's true place, made a
little wrong on purpose (see "Covering every case").

## The pieces

| Piece | Learned or written | What it does |
|---|---|---|
| Moving rack | written (scene) | slides the rack: random direction, speed, smooth or jerky, at random moments |
| Examiner | written (grading) | tube seated, upright, in the right cell; strongest push; neighbours not moved |
| Rack tracker | written first, trained only if needed | the rack's place, turn and speed |
| Reach | written | brings the tube to 3 cm above the slot and follows it |
| Softness controller | written | turns "how soft to be" into arm moves (below) |
| Hard force limit | written | one number: over it, the arm stops |
| **Insertion model** | **learned** | the last few cm: go in, follow, back off, ride along, let go |

**Why a softness controller.** v3's arm moves by position: it goes where it is told, as stiffly as it can. To be
"soft" sideways, a small program reads the force sensor and moves the hand a little **with** the push, more when
softness is high. The insertion model only chooses the softness; this program carries it out. This is called
*admittance control*.

## The insertion model

**It gets, 50 times a second:** the push (3 numbers) and the twist (3) from the force sensor; the tube's depth
in the hole; where the slot is compared with the tube's tip (2); the rack's speed (2); the hand's speed (3);
the gripper, open or closed. No wrist camera at first.

**It gives:** a small hand move (sideways, up or down, a little tilt), how soft to be sideways, and open or close.

**How it learns: trial and error** (*reinforcement learning*). It tries thousands of times in the simulation and
earns points for the result: many points for a tube seated, upright, in the right cell; points taken away for
strong pushes, a tilted or dropped tube, or touching a neighbour. Over the force limit, the try ends at once.
The full points table is in the [general plan](../../../failure-prevention/moving-racks/placing-while-moving.md).

**One model, not two.** The general plan has a *teacher* (sees the true rack place) and a *student* (copies it
with real sensors only). We try one model first: it sees only real sensors, and a second part that is used only
during training sees the truth and helps it learn faster. This is called *asymmetric actor-critic*. If that
fails, we go back to teacher and student.

**Where it trains: a stripped-down scene.** The arm, one rack, one tube. No balls, no balance, no centrifuge. It
runs much faster than the full scene.

## The steps

1. **Moving rack and examiner.** The rack on a motor-driven slide, moved by a random script. The examiner
   grades every try.
2. **Speed test** (about 5 minutes). How many tries per hour the stripped-down scene runs on this Mac. This
   turns the training times below into firm numbers.
3. **Program baseline.** Reach follows the true rack place; insertion is Step 4's force-guided slide, made to
   follow. This gives the number the model must beat.
4. **Train the insertion model**, in stages: a still rack, then slow moves, then fast and jerky moves, then moves
   at the worst moments (see below).
5. **Rack tracker.** Build it, then measure how wrong it is and how late it is. Those numbers set how wrong the
   model's input is made in training.
6. **Join everything:** tracker, reach, insertion, force limit. Test on scenes never used in training.
7. **Inside v3's whole job:** Step 1 puts the samples back into a moving sample rack.

**Done so far (21 Dec):** steps 1, 2, 3 and 7, and step 6 with the stand-in tracker; step 4's code is built and
runs (a tiny run on the Mac), the full training is for Kaggle. Step 5 is not built.

**A first goal (about 2 weeks):** one rack moving in a straight line, one cell, no wrist camera, the model given
the true rack place. This shows whether trial-and-error insertion works at all before the rest is built.

## Data and time

**Where to train:** Kaggle's free GPU (about 30 hours a week, 12 hours a session; the steps:
[kaggle/README.md](../../moving-racks/kaggle/README.md)). On this Mac's processor the full training would take
about 140 hours (measured, 21 Dec).

| Part | Data | Time to make or train |
|---|---|---|
| Reach | none (written) | none |
| Rack tracker | none if a program; about 6,000 pictures if a network is needed | 15 to 30 min to make, 15 to 20 min to train |
| **Insertion model** | no dataset: it makes its own tries. About **200,000 to 500,000 tries** of 1 to 2 seconds (10 to 50 million control steps) | **about 5 to 30 hours per training run** on this Mac at 4 workers (a guess until step 2's speed test). Several runs, while the points are tuned |

Ways to make the training cheaper: run it overnight while the Mac charges (6 workers), or rent a cloud GPU with
MuJoCo's GPU version (MJX / MuJoCo Playground), where tens of millions of steps take under an hour. Every run
over 30 minutes is agreed first.

**Work time: about 3.5 to 5.5 weeks.**

| Part | Time |
|---|---|
| Moving rack, examiner, program baseline | 3 to 4 days |
| Insertion model (the big unknown: tuning the points) | 1.5 to 3 weeks |
| Rack tracker | 2 to 3 days |
| Joining and testing | about 1 week |

## Covering every case

Nobody lists the cases by hand. Every training try is drawn at random, and the rare, risky moments are made
common on purpose.

1. **The rack starts moving at a chosen depth, not a chosen time.** Each try picks a depth: above the rack,
   tip at the hole, just through the top plate, deep, at the bottom, or just after letting go. The rack starts
   moving when the tube gets there. So "the rack moves just as the tip reaches the hole" happens in about 1 try
   in 6, not by luck.
2. **Everything else changes at random every try** (*domain randomization*):
   - **The rack's move:** direction, speed (0 to about 3 cm/s), smooth or jerky, how long, 1 to 3 moves,
     stopping halfway.
   - **The place:** the rack's place and turn, an edge or middle cell, neighbouring cells full or empty.
   - **The tube and grip:** the tube's weight, how far it hangs below the fingers, a small tilt or slip in the
     fingers.
   - **The physics:** friction.
   - **The sensors and the arm:** force sensor noise, offset and drift; how late the rack's place arrives (0.03
     to 0.15 s) and how wrong it is (as measured in step 5); how quickly the arm follows.
3. **Harder in stages** (*curriculum*): a still rack first, then slow moves, then fast and jerky ones.
4. **A fixed test grid.** Every depth × direction × speed × smooth or jerky, on scenes never used in training.
   A part of the grid that fails gets more tries in the next training run.

## Still to decide

- **How the rack moves:** how fast, how far, smooth or in jerks. Jerks make "inside the hole" much harder.
- **The wrist camera:** add the gap between the tip and the hole as an input later, or not.
- **Physics:** with 0.9 mm of room, the simulation's touch and friction decide everything. Step 4 only worked
  after the pads got twist friction (`PAD_TORSION`); expect fixes like that here.
- **A moving rack and "sleeping" bodies:** the tubes standing in a moving rack must wake and move with it
  without jumping (the seed 11 problem, [Step 6 results](../../step-6-whole-run/docs/results.md)).
