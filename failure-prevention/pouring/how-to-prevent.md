# Pouring: how to stop failures before they happen

This is a plan. Nothing is built yet. The failures are listed in [what can go wrong](what-can-go-wrong.md).

The arm stopping in the middle of a pour (failure 7.1) belongs to the safety system, so it is not covered here.

## Prevention or recovery?

| | Prevention (this page) | [Recovery](../../failure-recovery/pouring/failures.md) |
|---|---|---|
| **When** | Before and during a normal pour | After something has gone wrong |
| **Question** | How do we make the pour go right? | How do we notice it went wrong, and what do we do then? |
| **Examples** | Check the target container before pouring. Pour slowly near the end. Squeeze a little harder when a slip starts. | Too much went in. Liquid spilled. The container turned in the fingers. |

**A simple test:** if the pour carries on as normal, it is prevention. If the robot must stop the pour, or decide
what to do with a wrong result, it is recovery.

A check **before** a step belongs here: when it fails, nothing has gone wrong yet, so the robot simply does not
start that step.

## In short

- Nothing can make failures impossible. The aim is to make them **rare**. The ones that still happen are handled
  by failure recovery.
- A pour cannot be undone, so the robot **checks before it acts**, and does not start a step when a check fails.
- The robot **watches the liquid while it pours** and changes the tilt as it goes, instead of following a fixed
  movement.
- It **pours slowly near the end**, and aims a little **under** the target amount, then adds the rest in small
  amounts.
- It **moves gently**, so the liquid does not jump.
- **Simple equipment helps a lot:** containers with a spout, holders that keep containers straight, and a tray
  under the pouring area.

## Part 1: the main ideas

These ideas are used by companies and research groups that make robots handle liquids. Each one helps with
several failures.

### 1. Check before each step

- Before each step, the robot checks that everything is as it should be. If one check fails, it does **not** go
  on.
- Factories call this **mistake-proofing**: build the process so a mistake is stopped before it can do harm.
- This is the cheapest idea, and it stops the most failures. Most spills start with something that was already
  wrong before the pour: the wrong container, a lid still on, a container that leans.

### 2. Watch the liquid while pouring

- The robot does not tilt by a fixed amount. It **measures how much has gone in, many times a second**, and
  changes the tilt as it goes: more tilt if too little is coming, less if too much.
- Two ways to measure:
  - **A camera** looks at the target container. A trained model reads the liquid level from the picture.
  - **A weighing scale** under the target container weighs what has gone in.
- Research shows this works much better than a fixed movement, because every pour is a bit different: how full
  the held container is, how the liquid flows, how the container sits in the fingers.
- **Using both is best.** Each one checks the other. If they disagree, the robot slows down, so it has more time.

### 3. Pour slowly at the end, and aim a little under

- Liquid that has gone in cannot be taken out. So:
  - pour fast at first, then **slow down** as the level gets close to the target;
  - stop a little **before** the target;
  - wait for the reading to settle, then **add the rest in small amounts**.
- This is how a person pours carefully, too. It costs a few seconds, and it is the main protection against too
  much liquid.

### 4. Move gently

- Liquid in an open container moves when the container speeds up or stops suddenly.
- Robots that carry open containers use **smooth starts and smooth stops**: the speed changes slowly, never all at
  once. Research also shapes the movement so the liquid does not rock.
- Rule: carry open containers **upright, low and slowly**, and keep fast moves for empty or closed containers.

### 5. Hold it well, and notice if it moves

- Choose a grip that makes the container **tilt together with the hand**, not turn in the fingers.
- **Check the grip after picking:** the camera checks that the container is straight and held at the right height.
- **Feel a slip starting during the pour.** **Touch sensors** on the fingers feel the container starting to slide,
  a moment before it really slides. Research robots then squeeze a little harder, so it does not slide. Without
  these, a fixed squeeze often fails in pouring tests.

### 6. Let the equipment help

Many failures are easier to stop with simple equipment than with clever software:

| Equipment | What it stops |
|---|---|
| Containers with a **spout** | Liquid going the wrong way; liquid running down the outside |
| A **thin, water-repellent edge** on the spout | Drops hanging on the edge and running down the outside |
| **Holders** that keep the target container straight and in place | A leaning or moving target container |
| A **funnel** for thin target containers | Missing a small opening |
| A **tray** under the pouring area | Spills reaching the table or other samples |
| Containers that are **the same every time** (same type, same place) | Many setup mistakes |

### 7. Leave room for error

- **Never plan to fill a container to the top.** Set a maximum, for example 80% of what it can hold.
- **Never tilt past a set angle**, and never pour faster than a set speed.
- These limits are fixed in the program, so even a wrong reading cannot cause a big spill.

### 8. Practise before using real samples

- Test the pour first in the simulation, then with water, and only then with real samples.
- Count every failure by its cause, so we know which ones are still common.

## Part 2: checks for each step of the pour

### Step 1: before picking anything

The robot looks at the workspace with the camera and checks the **target container**:

- It is the right one (by its place, its label or its barcode).
- It is **in the expected place**, and standing **straight**.
- It is **empty**, or holds the expected amount.
- It is **big enough** for the planned amount, with room to spare (idea 7).
- Its **lid is off**.

And the **held container**:

- It is the right one.
- It holds **enough** liquid for the planned amount.
- Its **lid is off**.

If any check fails, the robot does not pour. *Stops: 1.1, 1.2.*

### Step 2: picking up and carrying

- Grip the container at the planned place, so it tilts together with the hand.
- **After picking,** check with the camera: is the container straight, and at the right height in the fingers?
  If not, put it down and pick it again. This is still safe, because no liquid has moved yet.
- Carry it **upright, slowly, with smooth starts and stops** (idea 4).
- Take a path that does **not pass over** other containers, and keeps away from them.

*Stops: 2.1, 2.2, and part of 4.1.*

### Step 3: lining up

- **Look again just before tilting.** The target container may have moved since step 1.
- Put the edge of the held container **just above the opening, slightly inside it**: not to the side, not too high,
  not touching.
- For a thin target container, use a funnel, or pour from a container with a spout.
- Check with the camera that the edge is above the opening. If not, move and check again. Do not start tilting
  until it is right.

*Stops: 3.1.*

### Step 4: tilting and pouring

- Tilt **slowly at first**, until the liquid starts to come out. This stops a sudden rush (4.2).
- Then let the measurement control the tilt (idea 2).
- **Feel for a slip starting** (idea 5), and squeeze a little harder when it does.
- **Keep the edge over the opening.** If it drifts a little, the arm moves a little to follow.
- **Never pour blind.** If the camera cannot see the level, for example because the arm is in front of it, pour
  more slowly and use the scale alone.
- Respect the fixed limits: maximum angle, maximum speed (idea 7).

If something goes wrong anyway (the container turns in the fingers, the edge moves away from the opening, or
neither the camera nor the scale can measure), the robot stops the pour. That is
[failure recovery](../../failure-recovery/pouring/failures.md).

*Stops: 4.1, 4.2, and part of 3.1.*

### Step 5: knowing how much

- Measure with the camera **and** the scale (idea 2).
- Slow down near the target, stop a little under it, wait, then top up in small amounts (idea 3).
- **A scale shows wrong numbers for a moment while liquid lands on it.** Wait about a second for the number to
  settle before deciding.
- Never pour more than the maximum for that container (idea 7), whatever the readings say.

*Stops: 5.1.*

### Step 6: stopping

- When it is time to stop, **turn the container back up quickly**, not slowly. A slow turn lets extra liquid out
  (6.1).
- Pour at a **steady, not too slow speed**. Very slow pouring is what makes liquid run down the outside (6.2).
- After turning back up, **wait a moment above the opening**, so the last drop falls into the target container.
- **Touch the edge gently to the inside wall** of the target container, so a hanging drop runs off inside. Lab
  machines that move liquid with thin tubes do the same to remove the last drop.
- Move away along a path that does **not pass over** other containers.

*Stops: 6.1, 6.2.*

### Step 7: putting the held container back

- Carry it back **upright and slowly**, the same as in step 2. It may still have liquid in it.

The checks after the pour (is the amount right? is anything wet?) are in
[failure recovery](../../failure-recovery/pouring/failures.md), because their job is to find failures that have
already happened.

## What can still go wrong

These measures make failures rare. They do not make them impossible. The failures that can still happen, how the
robot notices them, and what it does then, are in [failure recovery](../../failure-recovery/pouring/failures.md).
