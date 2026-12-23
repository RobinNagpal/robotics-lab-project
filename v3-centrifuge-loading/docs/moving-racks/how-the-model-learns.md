# How the Insertion Model Learns (in plain words)

This page explains the learned part of the moving-racks work for someone new to machine learning: what the
model does, what kind of learning it uses, where its practice data comes from, what goes in and out, and how
the training runs. For what is built and the results, see [built.md](built.md). For the reasons behind the
design, see [plan.md](plan.md).

## 1. The model's job

The robot puts a tube back into a rack cell, and the rack may slide while it does so. Most of the movement is
**programmed** (fixed code written by us): picking the tube up, carrying it above the right cell, and lowering
it to a few cm above the rack. The model takes over only for **the last few cm** (1 to 4 cm above the rack):
it follows the cell if it moves, finds the hole, pushes the tube in gently, and lets go.

Why learn this part instead of programming it? A sliding rack, a camera that sees it a little late, a tube that
can catch on the hole's edge: there are too many cases to write a rule for each. The programmed baseline
(`insertion/baseline.py`) already does well (63 of 64 tries); the model has to beat it.

## 2. What kind of learning: reinforcement learning (trial and error)

There are two common ways to teach a model:

- **Copying** (supervised learning, imitation learning). You show it many correct examples ("in this
  situation, do this") and it learns to copy them. ACT and SmolVLA in earlier steps worked like this. It
  needs someone (a person or a program) to produce the correct examples first.
- **Trial and error** (*reinforcement learning*, RL). Nobody shows it the right answer. It tries things in a
  simulation, gets **points** for good results and loses points for bad ones, and slowly changes itself to get
  more points. This is what we use here, because nobody has good examples of inserting into a moving rack.

The words used in RL:

| Word | Meaning here |
|---|---|
| **Environment** | the simulation: a hand holding a tube above one rack cell (`insertion/env.py`) |
| **Step** (decision) | one moment: the model reads the sensors and decides a move. 50 per second |
| **Try** (*episode*) | one insertion from start to end: seated, failed, or 8 s (400 steps) ran out |
| **Reward** (points) | what the try earned (table in section 5) |
| **Policy** | the model itself: sensor numbers in, a move out |

**The method is called PPO** (*Proximal Policy Optimization*), the most common RL method for robots. In
simple words: let the model play many tries, see which moves led to more points than expected, and change the
model **a little** so those moves become more likely. "A little" is the important part (that is what
"proximal" means): big changes make learning unstable, so each update is limited.

**PPO uses two networks** (a *network* is the model's adjustable maths: layers of numbers that turn inputs into
outputs; training changes these numbers):

- the **actor** (the policy): decides the moves. This is the one we keep and put on the robot.
- the **critic**: only during training, it guesses "how many points will we still get from here?". PPO
  compares the real result with this guess: better than guessed means the move was good. The critic is thrown
  away after training.

**Ours is "asymmetric".** The actor sees only what a real robot has (the sensors and the camera tracker, with
their errors). The critic is allowed to see **the truth** as well: where the rack really is, its real speed,
how much the tube leans. Better guesses from the critic mean faster learning, and the robot never needs the
truth, because only the actor goes on it.

The library is **Brax** (Google's RL library), and the physics is **MJX** (the GPU version of MuJoCo, the
same physics engine as v3). The GPU runs thousands of simulations at once, which is why we train on Kaggle.

## 3. Where the data comes from: there is no fixed dataset

In copying (ACT, SmolVLA) you record a dataset first, then train on it. **RL makes its own data while it
trains.** Every try is played in the simulation, with the current model making the moves. Its results are used
to improve the model, and then they are thrown away. The next tries use the improved model. In this way the
training plays about 150 million steps in all: hundreds of thousands of tries (a try lasts at most 400 steps,
and most end sooner).

**The variants come from randomness.** Every new try draws new settings at random, so the model never sees the
same case twice and cannot just memorise one. What changes each try:

| What changes | Range | Why |
|---|---|---|
| Does the rack move? How many moves, which way, how fast | 1 to 3 moves, up to 3 cm/s, within 5 cm | the real problem |
| Smooth or jerky moves (jerky = full speed at once) | 30 % jerky in stage 2 | a bump to the rack is sudden |
| **When** it starts moving | 5 cases (below), chosen on purpose | the risky moments must come up often |
| The tracker (camera): how late, how far off, how noisy | 0.02 to 0.14 s late, up to 0.7 mm off | a real camera is never exact |
| The wrist force sensor: offset and noise | up to 0.2 N off | a real sensor is never exact |
| Start: height above the rack, off the cell's centre | 1 to 4 cm up, up to 2 mm off | the programmed reach is not exact |
| Friction between tube and rack | 0.3 to 0.9 | unknown in real life |
| Tube weight (water inside) | 15 to 60 g | full or empty tubes |
| The arm: stiffness, lag, weight; the grip's tilt spring | about ±25 to 50 % around v3's measured values | the simulation is never exactly v3 |
| How hard a push along the tube makes it slip in the fingers | 3 to 5 N | v3's grip is weak |

The 5 "when does the rack start moving" cases: already moving at the start, while above the rack, when the
tip is at the top plate (the riskiest), while inside the hole, and at the bottom while letting go. Each comes
up in 15 to 25 % of the moving tries.

This way of training on many randomised versions is called **domain randomisation**. The idea: if the model
works across all of them, the real v3 (and later the real robot) is just one more version it can handle.

## 4. Inputs and outputs

**In: 22 numbers, 50 times a second.** Only what a real robot has:

| Numbers | What |
|---|---|
| 3 | push on the wrist sensor (sideways x, y, and up/down) |
| 3 | twist on the wrist sensor |
| 1 | how far the tube's tip still is above its seat |
| 2 | where the cell's centre is compared with the tip (from the tracker) |
| 2 | how fast the rack moves (from the tracker) |
| 3 | how fast the hand moves |
| 3 | how far the hand is behind where it was told to go (v3's arm lags about 0.2 s) |
| 5 | its own last decision |

Each number is scaled to about -1 to 1 (for example the push is divided by 5 N), because networks learn better
with numbers of similar size.

**Out: 5 numbers, each between -1 and 1:**

| Number | What |
|---|---|
| 2 | sideways speed (x, y), up to 4 cm/s |
| 1 | up or down speed, up to 3 cm/s |
| 1 | softness: how much the hand gives way sideways when pushed (helps the tube slide into the hole instead of jamming) |
| 1 | let go (above 0.5 = open the fingers; works only with the tip within 4 mm of the bottom) |

The model does **not** move the arm's joints itself. A fixed (programmed) **controller** turns these 5 numbers
into where the hand should go next: it aims 0.2 s ahead to make up for the arm's lag, avoids sudden jolts, and
**stops everything over 8 N**. That safety limit is not learned, so the model cannot learn to break it. In
the same way, the fingers ignore "let go" until the tube's tip is within 4 mm of the bottom (section 6 says
why).

## 5. The points (reward)

| What happened | Points |
|---|---|
| Each mm the tube goes down | + 0.03 |
| Off the cell's centre while above the rack | small minus, each step |
| Pushing over 1 N | small minus, each step |
| Tube leaning | small minus, each step |
| Each step (so it does not dawdle) | − 0.005 |
| Let go and the tube sits in its seat 0.5 s later | **+ 20** |
| Let go and it does not | − 3 |
| Over 8 N, slipped in the fingers, leaning over 8°, far off | − 10, the try ends |
| 8 s and still not let go | − 5 |

The big +20 is what it is really after. The small points along the way steer it, for example to push gently.
When each point is given, with pictures and short clips: [reward-system.md](reward-system.md). Exact values:
[built.md](built.md).

**Points later count less** (the *discount*). Training values a point by when it comes: a point 1 s later
counts 0.78 of a point now (the discount is 0.995 per step, and 0.995^50 = 0.78). This makes the model
prefer quick success, and it is why the sizes above matter: the ending (+20, −10) must still be big after the
discount, compared with the small points that pile up on the way.

## 6. What went wrong in the first run, and the lesson

The first Kaggle run (22 Dec) had smaller endings (+10 for seated, −5 for a failure), bigger per-step
penalties, a shorter-sighted discount (0.99), and no 4 mm rule for letting go. After 10 million steps the model
let go of the tube **at the very first step of every try**: it had learned to give up.

Two things together caused it:

1. **Giving up was a good deal.** Measured: with those points, a perfect insertion (the programmed baseline,
   64 of 64 seated) was worth −2.3 points after the discount, and letting go at once −5.1. Anything clumsy
   (which every model is at first) was worse than −5.1, because the small per-step penalties piled up. So
   the quickest way to stop losing points was to end the try at once.
2. **It never saw success.** A new model's moves are random, and its "let go" fired by chance about 1 step
   in 5, so almost every try ended with the tube dropped within 5 steps, long before reaching the bottom.
   The +10 for a seated tube was almost never seen, so nothing pulled the model towards it.

This is a well-known trap in reinforcement learning: when staying in a try costs more than leaving it, the
model learns to leave. The fixes: "let go" only works near the bottom (accidental drops are impossible), the
small penalties are 5 to 10 times smaller, the endings bigger, and the discount longer-sighted. Measured
again: the baseline is now worth +5.2, crudely ramming straight down +3.7, hovering −2.1, random moves −6.3,
and any failure −10. Going down now pays at every stage, and giving up never does.

The training also checks itself now: it stops on its own if the tries become very short, or if almost
nothing is seated after the first stage.

## 7. How the training runs

1. **2048 simulations run side by side** on the GPU, each with its own random settings (section 3).
2. Each one plays **20 steps** with the current model. Its moves are a little random at first (this is
   called *exploration*: trying new things), and the randomness shrinks as it learns.
3. PPO looks at all these steps (2048 × 20 = about 41 thousand), with the critic's guesses, and **updates the
   model a little** (4 passes over the data, in 32 small parts each).
4. Repeat. When a try ends, that simulation starts a fresh try with new random settings.

**Two stages, easy first** (like learning to drive in an empty car park first):

| Stage | The rack | Steps |
|---|---|---|
| 1 | slow (up to 1.2 cm/s) and smooth; still in 30 % of tries | 30 million |
| 2 | everything: up to 3 cm/s, jerky moves, moves at any height | 120 million |

Stage 2 starts from the stage 1 model.

**The model's size:** the actor has 3 layers of 128 numbers each (small, so it runs fast on the robot); the
critic has 4 layers of 256 (bigger, since it has the harder job of guessing points).

**Saves and time:** the model is saved every 10 million steps (`runs/NAME/policy.npz`), and a log line records
how well it does (`log.jsonl`: average points, how many tries seated). The full training takes about 11 hours
on Kaggle's two T4 GPUs (measured in the first run: about 45 minutes per 10 million steps). Kaggle stops a session at 12 hours, so the training stops cleanly before 11 hours and
the next session goes on from the last save ([kaggle/README.md](../../moving-racks/kaggle/README.md)).

## 8. How we know it worked

1. **The test grid** (`insertion/evaluate.py`): thousands of tries the model has not seen, scored by each case
   (when the rack started moving, smooth or jerky, how fast). The same test runs the programmed baseline, so
   we see where the model is better or worse.
2. **In v3:** the trained `policy.npz` goes where the baseline runs now, in Step 1 and in the whole job
   (`make v3-step1 POLICY=runs/full/policy.npz`). v3's full arm is not the training scene, so this is the real
   check.

If the model does not beat the baseline, the plan's fallback is a **teacher and student**: first train a
teacher that sees the truth, then train the student (sensors only) to copy it ([plan.md](plan.md)).
