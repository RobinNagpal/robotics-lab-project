# Pouring: failures that can still happen

This is a plan. Nothing is built yet.

The [prevention plan](../../failure-prevention/pouring/how-to-prevent.md) tries to make the pour go right. But some
failures can still happen, even when the robot does its best. This page lists them.

As before:

- the **held container** is the one in the arm's hand;
- the **target container** is the one the liquid goes into.

## Prevention or recovery?

| | Prevention | Recovery (these pages) |
|---|---|---|
| **When** | Before and during a normal pour | After something has gone wrong |
| **Question** | How do we make the pour go right? | How do we notice it went wrong, and what do we do then? |

**A simple test:** if the pour carries on as normal, it is prevention. If the robot must stop the pour, or decide
what to do with a wrong result, it is recovery.

## Why recovery is different for pouring

- **Moving racks:** most failures can be undone. A tube placed badly can be pulled out and placed again.
- **Pouring:** liquid that has moved **cannot be put back**. So recovery is mostly not "do it again". It is:
  1. **make it safe at once:** stop tilting and turn the container upright;
  2. **find out how bad it is:** how much went in, how much spilled, and where;
  3. **decide what to do with the result:** carry on, fix it, mark the sample, redo it, or call a person.

## Most likely

### 1. Too much went in

- **What happens:** the amount in the target container is more than planned. Sometimes it is even more than the
  **80% maximum fill**.
- **Why prevention cannot stop it:**
  - liquid keeps coming out for a moment while the container turns back up;
  - liquid can come out in a sudden rush, faster than the robot can react;
  - a reading can be late or wrong, for example bubbles hide the real level.
- **How bad it is** depends on how much too much:
  - a little over the target, but still inside the allowed range: no problem;
  - over the allowed range: the sample may be wrong;
  - over 80%: the container may spill when it is moved next.

### 2. Too little went in

- **What happens:** the robot stopped too early.
- **Why:** a wrong reading, the held container did not have enough, or the pour was stopped because of another
  failure.
- This is usually the easiest one to fix: **add a little more** (a top-up).

### 3. A small spill

- **What happens:** a few drops fall when the arm moves away, liquid runs down the outside of the held container,
  or a little splashes over the edge. Usually only 1-2% of the amount.
- **Why prevention cannot stop it:** a drop can always hang on the edge, and some liquids run down the outside more
  easily than others.
- **Where it lands matters more than how much:** in the tray, on the table, on the outside of the target container,
  or **into another open container**.

## Sometimes

### 4. The held container turns or slides in the fingers

- **What happens:** as the liquid moves to the edge, its weight moves too. The container turns or slides in the
  fingers, even though the robot squeezed harder.
- **Result:** the edge moves away from the opening, and liquid goes to the side.

### 5. The edge moves away from the opening

- **What happens:** the target container is bumped or moves, or the arm drifts.
- **Result:** the stream hits the top edge of the target container, or misses it.

### 6. The robot no longer knows how much has gone in

- **What happens:** the camera and the scale disagree more and more, or one of them stops working.
- **Result:** the robot cannot know when to stop. It must stop the pour at once.

### 7. The arm stops in the middle of the pour

- **What happens:** a person reaches in and the safety system stops the arm, or the power goes off. The held
  container is still tilted.
- **Result:** liquid may keep coming out. If the power is cut, the arm can slowly drop and tilt the container
  more.
- Stopping the arm is the safety system's job. **What happens after** (a half-done pour, maybe a spill) is
  recovery.

## Less likely, but the worst

### 8. The held container falls

- **What happens:** it slips out of the fingers.
- **Result:** all its liquid spills, the target container may fall over, and glass may break.

### 9. The right amount, in the wrong place, without the robot knowing

- **What happens:**
  - the liquid went into the wrong container;
  - a drop fell into an open container next to the target, and no one saw it.
- **Why it is the worst:** to the robot, everything looks fine. The amount is right, nothing is on the table. Only
  the result is wrong.

## Why some failures always remain

- **Liquids differ:** some form bubbles, some are thick, some are clear and hard to see.
- **Sensors are sometimes late or wrong:** the scale jumps while liquid lands on it, and the arm can block the
  camera.
- **Some things are too fast:** a sudden slip or a sudden rush can happen faster than the robot can react.
- **Training:** the robot learns in a simulation, and real liquid never flows exactly like simulated liquid.

## Two kinds of failure

| Kind | Which ones | What it means |
|---|---|---|
| **The robot can notice it** | 1, 2, 4, 5, 6, 7, 8, and most of 3 | The scale, the camera, the leak sensor or the fingers show that something is wrong |
| **Silent** | 9, and small drops in 3 that land where no camera looks | The robot thinks everything went well |

## How to deal with them

See the [solutions](solutions/):

- [Who watches, and who decides](solutions/who-watches-and-decides.md): which part notices each failure, how the
  robot knows the level is too high, and who makes the decision.
- [Rules and fixes](solutions/rules-and-fixes.md): the decisions written in advance: when to carry on, when to fix,
  when to stop, and the fix for each failure.
