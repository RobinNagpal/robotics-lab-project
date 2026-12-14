# Moving racks: failures that can still happen

This is a plan. Nothing is built yet.

The [prevention plan](../../failure-prevention/moving-racks/placing-while-moving.md) tries to stop failures
before they happen. But some failures can still happen, even when the robot does its best. This page lists them.

They will not happen every time. But there is a real chance they happen, so the robot must be ready for them.

Most of them happen at the same moment: **the last few millimetres of placing a tube, while the rack moves.**
There, the room is smallest, the overhead camera cannot see, and things touch.

**About the wrist camera.** Some failures below depend on whether we fit a
[wrist camera](../../failure-prevention/moving-racks/placing-while-moving.md#a-wrist-camera-helps-but-not-inside-the-hole)
on the gripper. Where it matters, it is noted. In short: it sees the tube's tip and the hole until the tip goes in,
and it sees the tube in the fingers. It cannot see inside the hole.

## Most likely

### 1. The tube is not fully down, or it leans

- **What happens:** the tube is partly in the hole when the rack moves. The hole wall pushes the tube. The tube
  rubs, sticks, and stops halfway or at an angle. If the robot lets go too early, the tube stays leaning.
- **Why prevention cannot stop it:**
  - The hole leaves only about 1 mm of room around the tube.
  - The camera sees a move about 0.1 s late. In that time the rack moves about 2 mm. So the tube *will* touch
    the wall. A fast wrist camera cuts this to about 1 mm, but the tube can still touch.
  - Inside the hole, no camera can see the tip, so the robot relies on force alone.
  - The robot is trained to move with the push, but this will not work every time.
  - The robot learned in a simulation, and friction in the simulation is never exactly like real life.

### 2. The tip hits the edge of the hole

- **What happens:** the rack moves just as the tube goes in. The tip lands on the edge of the hole instead of in
  it.
- **Why prevention cannot stop it:**
  - This is the most risky moment.
  - The arm and gripper block the overhead camera's view of the hole.
  - The rack can move at exactly that moment.
- **With a wrist camera:** it sees the tip and the hole, so this failure becomes less likely. But it still sees a
  move a little late, so it can still happen.
- A light hit does no harm. A harder hit can turn the tube in the fingers (failure 3).

### 3. The tube slips or turns in the fingers

- **What happens:** every push from the wall or the edge pushes the tube sideways in the fingers. After a few
  pushes, the tube moves in the grip.
- **Why it is dangerous:**
  - The robot works out how deep the tube is from how far it sticks out below the fingers.
  - It measures that only once, when it picks the tube up.
  - After a slip, that number is wrong. The robot may think the tube is down when it is not.
  - **Without a wrist camera, the robot does not know it has failed.**
- **With a wrist camera:** it sees the tube in the fingers, so it can notice the slip. Then this failure is no
  longer silent.

### 4. A neighbouring tube is knocked

- **What happens:** when the fingers open and the arm goes up, or when the tip hits the edge, a tube next to the
  slot is bumped. It leans, or liquid spills out of an open tube.
- **Why prevention cannot stop it:**
  - The tubes stand close together.
  - The open fingers are wider than one tube.
  - If the rack moves while the arm goes up, the fingers move sideways across the tubes.

## Sometimes

### 5. Picking goes wrong

- **What happens:** the rack moves while the fingers are closing on a tube. The tube is pulled out at an angle,
  held badly, or dropped.
- **Why prevention cannot stop it:** the plan says "give way, or open and back off", but the timing is tight. The
  rack can move at the exact moment the fingers close.

### 6. The force limit stops the arm with the tube half in

- **What happens:** the push becomes too strong, so the arm stops. The tube is stuck half in the hole. Nothing is
  broken, but the job cannot go on.
- **Why:** a sudden jerk of the rack, or a stuck tube. The force limit keeps things safe, but it does not fix the
  problem.

### 7. Liquid spills from tubes already in the rack

- **What happens:** the rack jerks, and open tubes standing in it wobble and spill.
- **Why prevention cannot stop it:** this is caused by the rack's own movement, not by the arm. The arm can do
  everything right and it still happens.

## Less likely, but the worst

### 8. Wrong slot or wrong rack, without knowing it

- **What happens:**
  - the tube goes into the wrong slot, or into a slot that already has a tube;
  - the robot picks the wrong tube;
  - two racks that look the same get their names swapped.
- **Why:** these are the loopholes from the [several racks](../../failure-prevention/moving-racks/multiple-racks.md)
  plan: a rack is hidden and swapped, turned right round, or leaves and comes back.
- **Why it is the worst:** to the robot, everything looks fine. Force, depth and camera all look normal. Only the
  result is wrong.

## Why some failures always remain

- **Physics:** 1 mm of room, a camera that sees moves a little late, and no camera can see inside the hole. Some
  touching and sticking will always happen, even with a wrist camera.
- **Training:** the robot learns in a simulation. Real life is always a bit different, so sometimes the robot
  meets something it never saw.
- **Vision:** a small error in where the slot is, or a lost rack name, and everything after it goes wrong.

## Two kinds of failure

| Kind | Which ones | What it means |
|---|---|---|
| **The robot can notice it** | 1, 2, 5, 6, and partly 4 and 7 | Force, depth or the camera show that something is wrong |
| **Silent** | 3 (unless a wrist camera watches the tube) and 8 | The robot thinks everything went well |

Silent failures are the hardest: the robot cannot fix a failure it does not know about.

## How to deal with them

See the [solutions](solutions/):

- [Who watches, and who decides](solutions/who-watches-and-decides.md): which part notices a problem, and how
  the insertion model is stopped and started again.
- [Rules and fixes](solutions/rules-and-fixes.md): when to stop everything, what can be undone, and the fix for
  each failure.
