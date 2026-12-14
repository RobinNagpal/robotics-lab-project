# Pouring: how to stop failures before they happen

This is a plan. Nothing is built yet. The failures are listed in [what can go wrong](what-can-go-wrong.md).

The arm stopping in the middle of a pour (failure 7.1) belongs to the safety system, so it is not covered here.

## In short

- Nothing can make failures impossible. The aim is to make them **rare**, and to **catch them early** while they
  are still small.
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
- **Using both is best.** Each one checks the other. If they disagree, the robot slows down or stops.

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
- **Keep checking during the pour.** Two ways:
  - the camera checks that the container has not turned in the fingers;
  - **touch sensors** on the fingers feel the container starting to slide, a moment before it really slides.
    Research robots then squeeze a little harder. Without these, a fixed squeeze often fails in pouring tests.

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

### Stopping a failure, or noticing it early

Some ideas **stop** a failure (a holder keeps the target container straight). Others **notice it early**, while it is
still small (a touch sensor feels the start of a slip). We need both kinds. When a failure is noticed, the robot
stops tilting and turns the container back up. What happens after that is failure recovery, which has its own page.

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
- **Keep checking the grip** (idea 5). If the container turns or starts to slide, turn it back up at once.
- **Keep checking the lining up.** If the edge moves away from the opening, turn back up, line up again, then go
  on.
- If the camera cannot see the level, for example because the arm is in front of it, **pause** and use the scale
  alone, or turn back up. Never keep pouring blind.
- Respect the fixed limits: maximum angle, maximum speed (idea 7).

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

### Step 7: after the pour

- **Check the amount** once more, when everything is still.
- **Look at the tray and the table** with the camera: is everything dry?
- Put the held container back, and check that it stands straight.
- Write down what happened (amount, time, any warnings), so later we can see which failures still happen.

## What can still go wrong

These measures make failures rare. They do not make them impossible. For example:

- a container can still slip suddenly, faster than any sensor can react;
- the camera and the scale can both be wrong at the same time;
- liquids differ: some form bubbles, some are thick, some are clear and hard to see;
- a drop can still fall when the arm moves away.

That is why prevention is not enough on its own. Noticing a failure and reacting to it is failure recovery, and
it has its own page.
