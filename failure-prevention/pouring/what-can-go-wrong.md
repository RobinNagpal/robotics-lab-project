# Pouring: what can go wrong

This is a plan. Nothing is built yet.

## The problem

- The arm holds a container (the **source**) and tilts it, so the liquid flows into another container (the
  **receiver**).
- The shapes can differ: tube into tube, tube into beaker, beaker into beaker.
- Whatever the shapes, the arm does the same thing: carry the source over the receiver, tilt it, stop at the right
  amount, tilt it back.

**Why prevention matters most here:** a failed placing can be undone (pull the tube out and try again). A pour
**cannot be undone.** Liquid that has spilled, or gone into the receiver, cannot be put back. So the robot must stop
failures before they happen. Recovery can mostly only stop early and limit the damage.

This page lists only the most important failures, grouped by when they happen. How to prevent each one is still
to be discussed.

## 1. Before the pour: the receiver

### 1.1 The receiver is not where the robot thinks, or it leans

- Its position was measured wrongly, or it was moved after the robot looked.
- If its holder leans, its opening (the **mouth**) is off to one side, and it overflows sooner on the low side.
- **Result:** the stream misses the mouth, or the receiver overflows early.

### 1.2 The receiver is not empty, or is too small

- It already holds some liquid, or a smaller container is there than planned.
- **Result:** the planned amount does not fit, and it overflows.

## 2. Gripping and carrying the source

### 2.1 A bad grip

- The source is held too low, too high, or from the wrong side.
- When the hand tilts, the source swings in the fingers like a door on a hinge, instead of tilting with the hand.
- **Result:** the source does not tilt as planned, or falls out.

### 2.2 Liquid sloshes out while carrying

- The source is open and full, and the arm moves or stops too quickly.
- **Result:** liquid jumps over the rim before the pour has even started.

## 3. Lining up

### 3.1 The edge of the source (the **lip**) is not over the mouth

- It is a little off to the side, too high, or too close.
- **Result:**
  - off to the side: the stream hits the rim and runs down the outside onto the table;
  - too high: the stream splashes;
  - too close: the source touches the receiver and can push it over.
- The smaller the mouth, the harder this is. Pouring from a wide beaker into a thin tube needs the most accuracy.

## 4. While tilting

### 4.1 The source slips or turns in the fingers

- As the liquid moves towards the lip, the weight shifts. The source slides or turns in the grip.
- **Result:** the lip moves away from the mouth in the middle of the pour. In the worst case the source is
  dropped: everything spills, the receiver may be knocked over, and glass may break.

### 4.2 Tilting too fast

- Nothing flows for a while, then a lot comes out at once.
- **Result:** a gush that splashes, or fills the receiver before the robot can react.

## 5. Knowing how much has been poured

### 5.1 Too much (overflow), or too little

- The robot reads the amount wrongly or too late. For example:
  - the arm or the source blocks the camera's view of the receiver;
  - the liquid is clear and hard to see, or foam hides the real level;
  - a scale under the receiver jumps for a moment while liquid lands on it.
- **Result:** too much (overflow, or the sample is wrong) or too little (the sample is wrong).

## 6. Stopping

### 6.1 Tilting back too slowly

- The robot decides to stop, but liquid keeps flowing while the source turns back.
- **Result:** more than planned goes in, or the receiver overflows.

### 6.2 Drips and liquid running down the outside

- With a slow pour, liquid can creep around the lip and run down the outside of the source.
- After the pour, a last drop hangs on the lip.
- **Result:** drops fall on the table, on other containers, or into the wrong container while the arm moves away.

## 7. A stop in the middle of the pour

### 7.1 The arm stops while the source is tilted

- A person reaches in and the safety system stops the arm, or power is lost.
- If the arm's power is cut, the arm can sag while the source is still tilted.
- **Result:** liquid keeps flowing with nobody controlling it, or the source drops.

## Most important

| Failure | Why it matters |
|---|---|
| 5.1 Too much or too little, 6.1 tilting back too slowly | The main purpose of the pour, and it cannot be undone |
| 3.1 Lip not over the mouth, 4.1 slips in the fingers | The main cause of spills on the table |
| 4.1 Dropping the source | Rare, but the worst damage |
| 6.2 Drips and running down the outside | Small spills that happen often |
| 7.1 Stop mid-pour | Easy to forget; links the pour to the safety system |
