# Moving racks, part 1: one rack

This is a plan. Nothing is built yet.

## The problem

- The workspace has **one rack** of tubes, and nothing is known about it beforehand: not where it is, and not
  how many slots it has.
- The arm picks tubes out of the rack, puts them somewhere else, and later puts them back.
- The rack **can move** at any time, even while the arm is picking or placing. It moves slowly: a few cm every
  few seconds.

## At the start: the first look

The camera looks at the workspace and finds:

1. **The rack:** where it is and which way it is turned. Together these are its *location*.
2. **The slots:** how many there are and where each one is on the rack.
3. **The tubes:** which slots hold a tube.

From this the robot makes a simple **map**: "rack at this location; slots 1-8; tubes in slots 1, 3 and 6".

Two rules make everything else work:

- **Remember a tube by its slot ("slot 3"), not by a spot on the table.** When the rack moves, slot 3 moves with
  it, so the robot just works out where slot 3 is now.
- **Work out the arm's movement fresh every time,** from where the arm is to where the slot is now. Nothing is
  stored and replayed. That is why a new location is not a problem: the robot simply calculates a new movement.

## Two ways to keep the location up to date

### Approach A: look again before each pick and each place

- **Before picking:** the camera looks again. If the rack has moved, the robot updates the map and works out
  the movement to the new location.
- **Before placing back:** the same. It finds the rack, works out where the slot is now, and checks the slot is
  still empty.
- **If the rack moves during the final move:** the arm goes up, looks again and tries again.
- **Good:** simple. A slower but very accurate vision model is fine, because it only runs a few times per tube.
- **Bad:** if the rack moves often, the arm keeps going up and retrying.

### Approach B: watch all the time

- The camera finds the rack's location many times a second (about every 0.1 s) and keeps the map up to date.
- **When the arm is moving towards the rack,** its target follows the slot as the slot moves.
- **When the arm is doing something else,** a rack move only updates the map. The arm is not interrupted.
- **Good:** handles a rack that moves during the pick or the place itself.
- **Bad:** needs a fast vision model.

| | A. Look before each pick / place | B. Watch all the time |
|---|---|---|
| Rack moves while the arm is away | ✅ | ✅ |
| Rack moves during a pick or place | Goes up and retries | ✅ Follows the slot |
| Vision speed needed | Slow is fine | Fast (about 10 pictures a second) |
| How hard to build | Easy | Medium |

With either approach, the **last few millimetres** are done by feel: the wrist's force sensor feels the tube
touch the bottom of the slot, and the arm can give way sideways if the rack pushes.

Near the slot, the arm and gripper block the overhead camera's view. A small **wrist camera** on the gripper can see
the tube's tip and the hole until the tip goes in (see [placing while the rack moves](placing-while-moving.md#a-wrist-camera-helps-but-not-inside-the-hole)).

## The cases

| # | What happens | What the robot does |
|---|---|---|
| 1 | The arm is doing something else, and the rack moves | Nothing breaks. Before the next pick or place it uses the new location (A: it looks again; B: the map is already up to date). |
| 2 | The arm is going down to pick a tube, and the rack moves | A: go up, look again, retry. B: follow the slot. |
| 3 | The fingers are round a tube still in its slot, and the rack moves | The arm gives way sideways, or opens and backs off. The tube just stays in its slot. Then retry. |
| 4 | The arm has picked a tube and is placing it somewhere else, and the rack moves | No effect on what the arm is doing. The robot still knows the tube belongs in slot 3. |
| 5 | The arm brings the tube back, and the rack has moved meanwhile | Find the rack again, work out where slot 3 is now, check it is empty, and place the tube there. |
| 6 | The tube is going into the slot when the rack moves | Above the rim: go up and retry (A), or follow (B). Partly in: give way sideways, feel it down to the bottom, let go. The hardest case: see [placing while the rack moves](placing-while-moving.md). |
| 7 | The rack is taken away while the arm is empty | Stop at a safe spot, pause and wait for the rack. |
| 8 | The rack is taken away while the arm holds a tube | Hold the tube up high and wait a short time. If the rack does not come back, put the tube in a fixed spare holder, pause and tell the operator. Never drop it. |
| 9 | The rack comes back (maybe at a new place, maybe turned) | Do the first look again: location, slots, which slots have tubes. Compare with the map, and ask the operator if anything does not match. |

**One catch in case 9.** A rack with an even grid of slots looks the same when turned right round, so slot 1 and
the last slot swap places.
- The tubes left in the rack usually show which way round it is.
- If they cannot (for example the rack is empty), the robot asks the operator rather than guess.
- With Approach B, if the rack never left the camera's view, the robot saw it turn and knows anyway.

## How to build it

- [Vision model + programmed movement](one-rack/vision-and-program.md): a vision model finds the rack, and a
  program works out the arm's movement. This is the standard way.
- [Learning for everything](one-rack/all-learning.md): one trained model looks at the camera and moves the arm.

**Suggestion:**
1. Build the vision + program way first, with Approach A.
2. Add Approach B if the arm retries too often.
3. Then use the program as the teacher to train the learning way, and compare the two on the same tests.

## Still to decide

- Does a motor or a person move the rack?
- Does it only slide, or can it also turn?
- Where does the spare holder (case 8) go?
