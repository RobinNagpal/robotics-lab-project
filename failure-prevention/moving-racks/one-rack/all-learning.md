# One rack: learning for everything

Part of [Moving racks, part 1: one rack](../one-rack.md).

**One trained model** looks at the camera pictures and moves the arm. There is no separate vision step and no
separate path planner.

## How it works

- **Every 0.1 s the model gets:**
  - the camera pictures;
  - the arm's joint angles;
  - the target, for example "slot 3".
- **It gives:** the arm's next small moves.
- **Why it can handle a moving rack:** it decides again from fresh pictures every 0.1 s, so a rack that moved is
  just a new picture.

Two things to get right:

- **Tell it the target every time.** When the tube is out, the rack shows only an empty slot, and the model has
  no memory of which slot was home.
- **Do not let it move blind for long.** It should decide again often. Otherwise the rack moves on and the arm
  misses.

## The training data

The model learns by copying examples. Each example shows the job done correctly, picture by picture.

### One example (an "episode")

An episode is **one recording of one small job**, from start to end. For example, "pick the tube from slot 3"
or "put the tube back in slot 3".

**Saved 10 times a second (each of these is a *frame*):**

| Saved | Example |
|---|---|
| A picture from each camera | 2-3 pictures |
| The arm's joint angles and how open the gripper is | 6 angles + 1 gripper value |
| **The action:** where the arm was told to move next | the next joint angles + gripper |

**Saved once per episode:** the task, for example "pick from slot 3".

Here is what one episode, "pick the tube from slot 3", could look like, with the rack moving partway through:

| Time | What happens | Action saved |
|---|---|---|
| 0.0 s | Rack still; arm at its start position | move towards slot 3 |
| 1.0 s | Arm above slot 3 | go down |
| 1.4 s | **Rack starts sliding 3 cm to the right** | go down **and** move right with the slot |
| 2.2 s | Fingers round the tube; rack stops | close the gripper |
| 2.8 s | Tube gripped | lift straight up |
| 3.5 s | Tube clear of the rack | end |

That is 35 frames. From examples like this, the model learns: "when the slot moves in the picture, move with it".

### Who makes the examples

- A **teacher program** does the job in the simulation, and every frame is recorded.
- In the simulation, the teacher can **read the rack's true location directly**, so its moves are always
  correct.
- The model never gets that true location. It only sees the pictures, so it has to learn to find the rack and
  the slot by itself.

### What changes from one episode to the next

The model only learns what it has seen, so the examples must cover every situation:

- **Rack:** where it starts, and how it is turned.
- **Slot:** which slot is the target, and which other slots hold tubes.
- **Rack shape:** if real racks differ, some racks with different numbers of slots.
- **When the rack moves:**
  - not at all;
  - before the pick;
  - while the arm goes down;
  - while the fingers hold the tube;
  - while the arm is away;
  - while it places the tube back.
- **How the rack moves:** how far, in which direction, and how fast.
- **Small pushes to the arm (2-5 mm),** with the teacher's correction recorded. This teaches the model to recover
  when it is a little off.
- **Small changes to light and camera angle,** so the model does not depend on one exact picture.

### How many examples

A rough first plan:

- **Picks:** 8 slots × 6 "when the rack moves" cases × 5 random variations = about 240 episodes.
- **Places:** about the same again.
- **Total:** about 500 episodes. At about 4 s each, that is about 20,000 frames.

Start smaller, test, and add examples where the model fails.

### Improve with extra rounds

- Let the trained model drive in the simulation while the teacher watches.
- Wherever the model goes wrong, the teacher records what it should have done.
- Add those to the data and train again. This method is called *DAgger*.

### How the data is split

| Part | Used for |
|---|---|
| Training episodes | Teaching the model |
| Check episodes | Watching progress during training |
| Test scenes | The final score. These are never recorded, and every model is tested on the same ones |

### What is not in the data

- **The rack being taken away.** It is rare, so it is handled by written rules (see below), not learned.
- **Failures.** The teacher only shows good moves. Recoveries from small pushes are included.

## Models

Models fall into two groups:

- **Small models** are trained only on our examples.
- **Pretrained models** have already learned from huge robot datasets, so we only fine-tune them on our examples.

There is no single "most accurate" model. For one narrow job with plenty of simulation data, a small model
often does as well as a big one.

**Small models (trained only on our data):**

| Model | What it is | Laptop? | Note for a moving rack |
|---|---|---|---|
| **ACT** | Learns from pictures; plans a short chunk of moves and blends each new plan with the last | Yes | Fast; a common first choice |
| **Diffusion Policy** | Builds smooth moves step by step; copes when there is more than one good way | Yes, slower | Often the most accurate of the small models |
| **3D Diffusion Policy (DP3)** | Like Diffusion Policy, but sees a 3D point cloud from the depth camera instead of flat pictures | Yes | Sees where the rack is in 3D directly; learns from fewer examples |
| **VQ-BeT** | A transformer that picks from a learned set of short moves | Yes | Fast; less used |

**Pretrained models (fine-tuned on our data):**

| Model | What it is | Laptop? | Note |
|---|---|---|---|
| **Octo** | A small open model trained on many robots | Yes | Easy to fine-tune |
| **SmolVLA** | A small model that takes pictures + words | Yes | Light; needs enough training |
| **OpenVLA / OpenVLA-OFT** | A 7-billion-parameter model; OFT is the faster, more accurate version | No (needs a big GPU) | The original is too slow to follow a moving rack; OFT fixes much of that |
| **RDT-1B** | A large diffusion model, made for two-arm robots | No | Strong at smooth motion |
| **π0 / π0-FAST / π0.5** | Large models from Physical Intelligence, trained on many robots | No (cloud GPU) | Among the strongest open models |
| **GR00T N1.x** | NVIDIA's large model | No (NVIDIA GPU) | Similar to π0 |
| **Gemini Robotics** | Google DeepMind's model | No | Not openly available (limited access only) |

**Suggestion:**
1. Start with **Diffusion Policy** or **ACT**: small, fast, and enough for one job.
2. Try **DP3**, because 3D position is exactly what this job needs.
3. Then compare with one pretrained model: **π0.5** on a cloud machine, or **SmolVLA** on the laptop.

Test them all on the same test scenes.

## Rules still needed

Rare events stay as written rules around the model, because they must never go wrong:

- **Rack taken away:** stop the model, hold the tube, then park it.
- **Rack comes back:** do the first look again.
- **Safety:** force limits stop the arm whatever the model says.

## Good and bad

- **Good:** following the rack comes naturally, with no follow program to write.
- **Bad:**
  - It needs many examples with the rack moving.
  - It is harder to trust, and harder to see why it failed.
  - It still needs the written rules.
