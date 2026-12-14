# Who watches, and who decides

This is a plan. Nothing is built yet. The failures it deals with are in [failures](../failures.md). The rules and
the fix for each failure are in [rules and fixes](rules-and-fixes.md).

## In short

- The **insertion model** puts the tube in the hole.
- Small helpers, called **watchers**, check if something is wrong.
- One **boss**, called the **supervisor**, listens to the watchers and decides what to do.
- Nobody tells the insertion model "you failed". The boss simply stops it, and later starts it again.

## The four parts

### 1. The insertion model

- This is the learned model that puts the tube into the hole.
- 50 times a second, it looks at the force, the depth and the camera, and gives one small move.
- It fixes **small** problems by itself, because it learned to:
  - the tip hits the edge of the hole: it goes up and tries again;
  - the wall pushes the tube: it moves with the push.

### 2. The force limit

- One fixed number. It is not a model. It is inside the arm itself.
- It checks the push about 1000 times a second.
- If the push is too strong, the arm stops at once and holds still. Then it tells the boss.

### 3. The watchers

- Small checks. They only look. They never move the arm.
- Each one says only **"OK"** or **"something is wrong"**.

| Watcher | When it works | What it asks | What it is |
|---|---|---|---|
| **"Not normal" detector** | While the tube goes in | Does this look like a normal insertion? | Learned model (new) |
| **Timer** | While the tube goes in | Is this taking too long? | Simple count |
| **Try counter** | All the time | How many tries so far? | Simple count |
| **Tube-in-fingers check** | While the tube goes in | Did the tube slip in the fingers? | Learned model (new), uses the wrist camera |
| **Placing check** | After the tube is let go | Is the tube fully down and straight? | Learned model (new) |
| **Before/after check** | After the tube is let go | Did the tubes next to it move? Did anything spill? | Learned model (new) |
| **Map check** | Before and after placing | Is this the right slot, in the right rack? | The vision model we already have |

**About the "not normal" detector:**

- It learns only from **good** insertions. So it knows what "good" looks like.
- When an insertion looks different from all the good ones, it raises an alarm.
- It does not need to know *what* the problem is. So it can also catch problems nobody thought of.

### 4. The supervisor (the boss)

- A normal program, not a learned model. It follows fixed steps.
- It hears every watcher and the force limit.
- It decides what to do: hold still, go back up, try again, undo, put the tube aside, or stop everything.
- It decides **who moves the arm**.
- It turns on the warning light and sends the message to people.

## How the boss stops the insertion model

Every move from the insertion model goes **through the boss** before it reaches the arm:

```
 Insertion model ──move──▶ ┌────────┐ ──move──▶ Arm
                           │  Boss  │
 Watchers ── "OK" or ────▶ │        │ ◀── force limit
             "wrong"       └────────┘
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
| 2 | The push keeps growing. This does not look like any good insertion. | The "not normal" detector raises an alarm. |
| 3 | The boss stops passing the insertion model's moves on. | Boss: the arm holds still. |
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
| 2 | The tube's top is 4 mm too high. It is not fully down. | Placing check: "wrong" |
| 3 | Decide to undo: pick the tube again, and place it again. | Boss |
| 4 | The arm grips the tube from the top and lifts it a little. | Pick |
| 5 | Placing starts again, like a normal new job. | Insertion model |
| 6 | Check again: OK. | Placing check |
| 7 | If it is still wrong: put the tube aside, or stop everything (see [rules and fixes](rules-and-fixes.md)). | Boss |

Again, the insertion model is never told "you failed". It is only given a job.

## Can the insertion model notice its own mistakes?

- We can teach it one more thing: to **give up**. In training, giving up loses a few points, and failing loses
  many points. So it learns to give up when things look bad.
- This is a good extra, but it cannot replace the watchers. A model is often **most sure of itself exactly when
  it is wrong**, in a situation it has never seen. Something outside the model must check it.

## Why the boss is a fixed program, not a learned model

- Its choices are few and clear: hold, go up, try again, undo, put aside, stop.
- These choices decide when the robot stops and calls a person. They must be easy to predict and easy to check.
- This is how it is done in industry.
- The learning stays where it helps most: the insertion model and the watchers.
