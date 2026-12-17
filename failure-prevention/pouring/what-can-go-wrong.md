# Pouring: what can go wrong

This is a plan. Nothing is built yet.

## The problem

- The arm holds a container and tilts it, so the liquid goes into another container.
- In this page:
  - the **held container** is the one in the arm's hand;
  - the **target container** is the one the liquid goes into.
- The shapes can be different: tube into tube, tube into beaker, beaker into beaker.
- The arm always does the same thing: move the held container above the target container, tilt it, stop at the
  right amount, and turn it back up.

**Why we must stop failures before they happen:** if placing a tube fails, the robot can pull it out and try again.
A pour **cannot be undone.** Liquid on the table, or in the target container, cannot be put back. So most of the
work must go into stopping failures before they happen.

This page lists only the most important failures, in the order they can happen. How to stop each one is in
[how to prevent](how-to-prevent.md). The failures that still happen, and what the robot does then, are in
[failure recovery](../../failure-recovery/pouring/failures.md).

## 1. Before the pour: the target container

### 1.1 The target container is not where the robot thinks, or it leans

- The robot measured its place wrongly, or someone moved it after the robot looked.
- If it leans, its opening is not straight up, and liquid spills over the top sooner on the lower side.
- **Result:** the liquid misses the opening, or spills over the top too early.

### 1.2 The target container is not empty, or is too small

- It already has some liquid in it, or it is smaller than planned.
- **Result:** the planned amount does not fit, and liquid spills over the top.

## 2. Holding and moving the held container

### 2.1 A bad grip

- The fingers hold the container too low, too high, or on the wrong side.
- When the hand tilts, the container turns in the fingers (like a door turning on its hinges) instead of tilting
  with the hand.
- **Result:** the container does not tilt as planned, or falls out of the fingers.

### 2.2 Liquid spills while the arm moves

- The held container is open and full, and the arm moves or stops too suddenly.
- **Result:** liquid jumps out over the top before the pour has even started.

## 3. Lining up

### 3.1 The edge of the held container is not above the opening

- The edge it pours from is a little to the side, too high, or too close.
- **Result:**
  - to the side: the liquid hits the top edge of the target container and runs down its outside onto the table;
  - too high: the liquid falls far and splashes;
  - too close: the two containers touch, and the target container can fall over.
- The smaller the opening, the harder this is. Pouring from a wide beaker into a thin tube is the hardest.

## 4. While tilting

### 4.1 The held container slips or turns in the fingers

- As the liquid moves towards the edge, the weight moves too. The container slides or turns in the fingers.
- **Result:** the edge moves away from the opening in the middle of the pour. In the worst case the container
  falls: all the liquid spills, the target container may fall over, and glass may break.

### 4.2 Tilting too fast

- At first nothing comes out. Then, suddenly, a lot comes out at once.
- **Result:** the liquid splashes, or fills the target container before the robot has time to stop.

## 5. Knowing how much has been poured

### 5.1 Too much or too little

- The robot measures the amount wrongly, or too late. For example:
  - the arm or the held container is in front of the camera, so the camera cannot see the target container;
  - the liquid is clear, so it is hard to see, or bubbles on top hide the real level;
  - a weighing scale under the target container shows a wrong number for a moment while liquid falls onto it.
- **Result:** too much (liquid spills over the top, or the sample is wrong) or too little (the sample is wrong).

## 6. Stopping

### 6.1 Turning back too slowly

- The robot decides to stop, but liquid keeps coming out while the container turns back up.
- **Result:** more liquid goes in than planned, or it spills over the top.

### 6.2 Drops, and liquid running down the outside

- When pouring slowly, some liquid can go around the edge and run down the outside of the held container.
- At the end, a last drop can hang on the edge.
- **Result:** drops fall on the table, on other containers, or into the wrong container as the arm moves away.

## 7. The arm stops in the middle of the pour

### 7.1 The arm stops while the container is tilted

- A person reaches in and the safety system stops the arm, or the power goes off.
- If the arm's power is cut, the arm can slowly drop down while the container is still tilted.
- **Result:** liquid keeps coming out and nothing controls it, or the container falls.

## Most important

| Failure | Why it matters |
|---|---|
| 5.1 Too much or too little, 6.1 turning back too slowly | Getting the right amount is the whole point of pouring, and it cannot be undone |
| 3.1 Edge not above the opening, 4.1 slips in the fingers | The main reasons liquid ends up on the table |
| 4.1 The held container falls | Does not happen often, but does the most damage |
| 6.2 Drops and liquid running down the outside | Small spills, but they happen often |
| 7.1 The arm stops mid-pour | Easy to forget; connects pouring to the safety system |
