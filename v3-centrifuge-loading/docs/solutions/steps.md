# How the Robot Does the Job, Step by Step

Read the [problem statement](../problem-statement/problem-statement.md) first: it explains the task. This
page explains how the robot does each step, and with which tools. What is done and what is left:
[where we are](../where-we-are.md).

Each step also has a one-page **overview**: what we tried, what happened, and where it stands now, with
pictures. From there, each overview links to the step's own folder, which has the full details (`approach.md`
and `results.md`).

| Overview | What it covers |
|---|---|
| [Simulation environment](simulation-environment.md) | the bench, the objects, the cameras and why they stand where they do |
| [Step 0: Find](step-0-find.md) | Gemini, then SAM 3; why we added two cameras |
| [Step 1: Weigh](step-1-weigh.md) | how the robot reads the weight; the programmed arm; SmolVLA |
| [Step 2: Plan](step-2-plan.md) | the solver and the rules it follows |
| [Step 3: Fill](step-3-fill.md) | the grip for pouring, pouring in rounds, the cap |
| [Step 4: Load](step-4-load.md) | sliding tubes into the slanted holes by feel |
| [Step 5: Report](step-5-report.md) | the camera check, the report, why the lid stays open |
| [Step 6: Whole run](step-6-whole-run.md) | all steps together, and what that found |

## The whole job at a glance

```
 Step 0  FIND     cameras ──► SAM 3 outlines each tube ──► our rules say what it is and which cell it is in
 Step 1  WEIGH    each sample: rack ──► balance ──► read the weight ──► back to its cell
 Step 2  PLAN     the weights ──► a solver picks the holes, the balance tube weights and the loading order
 Step 3  FILL     pour water into an empty tube on the balance until it weighs the target, then cap it
 Step 4  LOAD     each tube: carry it to its hole ──► slide it in, feeling with the wrist force sensor
 Step 5  REPORT   the rotor camera checks each tube is in ──► "Balanced: 0.33 g out"
 Step 6  WHOLE    Steps 0 to 5 one after another, each using what the earlier steps found
```

## Programmed or learned?

There are two ways to make a robot do something:

- **Programmed**: we write the rules and the moves in code. It does exactly what we wrote, every time.
- **Learned**: an AI model is trained on many examples and works out the moves itself, often from camera
  pictures. It can cope with things we did not plan for, but it needs a lot of examples, training time and
  often a big computer.

The plan was to use AI models from the big robotics companies. Today **every step is programmed**, and the
models were either tested on the side or are waiting. Why is in [the models we tried](#the-models-we-tried).

| Step | Used today | What was planned or tried |
|---|---|---|
| 0 Find | **SAM 3** (an AI model, used as it comes, no training) + our rules | Gemini Robotics-ER 2: worked perfectly on 4 scenes, then the API limit stopped it |
| 1 Weigh | **programmed** arm moves | π0.5 (needs a rented GPU, not started); SmolVLA (trained once, 0 of 6) |
| 2 Plan | **programmed** solver (plain maths) | Gemini to talk through the plan, using the solver as a tool: not started |
| 3 Fill | **programmed** pour that watches the balance | no model planned: it is a simple "pour until the weight is right" loop |
| 4 Load | **programmed** moves guided by the wrist force sensor | π0.5 for the carry: not started |
| 5 Report | **programmed** check with the rotor camera | Gemini to check the final picture: not started |
| 6 Whole run | **programmed**: fixed code runs the steps in order | Gemini to decide the order and fix failures: not started |

## Each step

### Step 0: Find Everything

**What:** which rack cells hold a tube, and what each tube is: a sample (and its colour), water, or empty.

**How:** **SAM 3**, a free AI model from Meta, draws an outline around every tube and every cap in the
picture from the high rack camera. Then simple rules decide: a tube with a cap is a sample; the main colour
inside it is the sample's colour; an open tube that is blue inside is water; otherwise it is empty. The depth
picture turns each tube's place in the picture into a place on the bench, and the nearest rack cell is its
cell. The racks' places are known in advance (see the problem statement), so only "which cell?" has to be
found.

**Result:** every tube found and named right on all 20 test scenes.
Overview: [Step 0](step-0-find.md).

### Step 1: Weigh Each Sample

**What:** for each sample, pick it up from its cell by the cap, stand it in the balance's holder, let go,
read the weight, then put it back in its cell.

**How the robot knows the weight:** the balance tells it. The balance measures how hard the tube presses on
its pan and shows the weight in grams, to 0.01 g, like a kitchen scale. The robot gets that number directly,
as a lab robot gets it from a balance plugged into its computer by a cable. It does **not** read the display
with a camera, and the arm does **not** feel the weight in its fingers. The robot waits until the number stops
changing for half a second, then takes it.

**How the arm moves:** programmed. Every move is a straight line; the code works out the joint angles for
each small piece of it, and checks first that the arm and the tube will not hit anything. If a move would hit
something, the arm refuses and stays still.

**Result:** 60 of 60 samples weighed and put back; the reading is within 0.002 g of the true weight.
Overview: [Step 1](step-1-weigh.md).

### Step 2: Plan the Load

**What:** from the weights, decide which hole each tube goes in, whether a balance tube is needed and how
heavy it must be, and the order to load them. The rotor counts as balanced when the pull of all the tubes
together is under 1.0 g.

**How:** a small **solver** in plain code. It tries every way of placing the tubes in the six holes (at most
720) and picks the best. It adds a balance tube only when no placement of the samples alone is balanced. It
also makes sure every tube has an empty hole beside it when it goes in, because the gripper's fingers need the
room. No AI model is needed: this is exact maths, which code does better than a language model.

**Result:** 100 of 100 test scenes planned right, in about 1.5 ms each.
Overview: [Step 2](step-2-plan.md).

### Step 3: Fill a Balance Tube

**What:** for a sample with no partner, fill an empty tube with water until it weighs the same as that
sample, then screw a spare cap on it.

**How:** the robot stands the empty tube on the balance. It picks up a water tube from the side (so the
opening stays free) and tips it over the empty tube, watching the balance's number as the water goes in. The
water comes out in rushes, so it pours in small rounds: tip a little until some water lands, tip back, read
the weight, and decide how much more is needed. It stops when the weight is close enough to the target.

**Result:** 30 of 30 balance tubes filled. Weak point: sometimes a rush brings too much water (once it
overfilled a small tube), and a little water spills on most scenes.
Overview: [Step 3](step-3-fill.md).

### Step 4: Load the Rotor

**What:** put each tube into its planned hole, all the way to the bottom.

**How:** the holes lean at 35° and leave less than 1 mm of room, so the tube must go in straight. The robot
holds the tube by its cap, tilts it to the hole's angle, and slides it in slowly along the hole. The **force
sensor in its wrist** feels when the tube pushes back: the robot pauses so the tube can settle, and near the
bottom a push back means the tube is all the way in, so it stops and lets go. If a tube gets stuck halfway, the robot pulls it back,
loosens its grip a little so the tube can straighten, and slides it in again.

**Result:** 75 of 75 tubes put in on 20 test jobs, with nothing spilled.
Overview: [Step 4](step-4-load.md).

### Step 5: Close the Lid and Report

**What:** check every tube is fully in, and say whether the rotor is balanced.

**How:** the **rotor camera**'s depth picture shows how high each tube's top is. If a tube sits higher than a
fully-in tube would, it is stuck and the robot says so. Then the robot works out the balance from the weights
it read itself (Steps 1 and 3) and the holes it used, and reports it, for example "Balanced: 0.33 g out".

**The lid is left open:** where the centrifuge stands now, the arm cannot reach far enough to push the lid
shut ([lid study](../../step-5-close-and-report/docs/lid-reach.md)).

**Result:** the robot's report agrees with the true answer on 20 of 20 scenes.
Overview: [Step 5](step-5-report.md).

### Step 6: The Whole Run

**What:** run Steps 0 to 5 one after another, with no help. Each step uses only what the earlier steps found:
the tubes from Step 0, the weights from Step 1, and so on.

**How:** fixed code calls the steps in order. The plan was for Gemini to decide what to do next and to fix
failures by itself; that waits for Gemini access.

**Result:** 19 of 20 rotors balanced. The one miss was Step 3 overfilling a tube, and the robot reported it.
Overview: [Step 6](step-6-whole-run.md).

## The models we tried

| Model | Made by | What it is | What happened |
|---|---|---|---|
| **Gemini Robotics-ER 2** | Google | an AI you send a picture and a question; it answers in words and points at things | Tried first for Step 0. With the high rack camera it named every tube right (24 of 24 on 4 scenes, about $0.20). Then every call was refused: "You exceeded your current quota, please check your plan and billing details". The key's usage limit was reached, so we stopped calling it until that is sorted out |
| **SAM 3** | Meta | a free AI that draws an outline around every object you name ("tube") | Tried next for Step 0, as a free model that runs on this Mac. As accurate as Gemini on these scenes, so Step 0 uses it |
| **π0.5** | Physical Intelligence | a big AI that drives a robot arm from camera pictures and a sentence ("put the red tube on the balance") | Planned for Steps 1 and 4. Training it needs a GPU with 48 GB of memory, far more than this Mac; renting one costs about $2 an hour. Waiting for cloud credits: not started |
| **SmolVLA** | Hugging Face (LeRobot) | a small version of the same idea, small enough to train on this Mac | Tried instead of π0.5 for Step 1. It learned from 120 recordings of the programmed arm doing the job. After 2 hours of training it knew where to go but not how to grip: 0 of 6 tries. It needs much more training, so the programmed arm stays |

The programmed arm is also the **teacher** for the learned models: it does the job while we record the
pictures and moves, and the model learns from those recordings. So the programmed version had to come first.

## Choices we made to keep it simple

- **One arm**, and everything is within its reach.
- **The bench is set up in advance**: the racks, the balance and the centrifuge stand in known places. Only
  the tubes change from job to job.
- **At most 4 tubes in the rotor.** The fingers need an empty hole beside the one a tube goes into, so a full
  rotor of 6 could not be loaded.
- **Water is poured from a tube**, not measured with a pipette.
- **Two water tubes**, one for each balance tube, because two balance tubes can need more water than one tube
  holds.
- **The rotor never spins.** The job ends with the tubes loaded; the balance is worked out from the weights.
- **Every grip was checked against every move of the whole job before any step was built**
  ([grip plan](../../grasp-plan/docs/results.md)), so no step would find out too late that a grip does not
  work.
