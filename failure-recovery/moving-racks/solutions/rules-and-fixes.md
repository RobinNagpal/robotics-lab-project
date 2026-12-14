# Rules and fixes

This is a plan. Nothing is built yet. The failures are in [failures](../failures.md). Who notices them and who
decides is in [who watches, and who decides](who-watches-and-decides.md).

## In short

- Every tube is checked **after picking**, **while going in**, and **after placing**.
- When something is wrong, the boss always follows **the same steps**, from mild to strong.
- Most mistakes can be **undone**: pick the tube again and place it again.
- Some cannot be undone. Then the robot **stops everything** and calls a person.

## The four checks

| When | What is checked |
|---|---|
| **1. After picking** | Is there a tube in the fingers? Is it straight, and held at the right height? |
| **2. While the tube goes in** | Does this look like a normal insertion? Is the push too strong? |
| **3. After placing** | Is the tube fully down, straight, and in the right slot? Did the tubes next to it move? |
| **4. Now and then, when the racks are still** | Does what the camera sees match the robot's map of the racks? |

## The steps the boss follows

From mild to strong:

1. **Hold still.**
2. **Go back up** to a safe height.
3. **Try again.** At most 2 times, and only if the step can be undone.
4. **Undo it:** pick the tube again, and place it again.
5. **Put it aside and carry on:** put the tube in a spare holder, mark it "needs checking", and go on with the
   other tubes.
6. **Stop everything and call a person**, if one of the hard lines below is crossed.

**Simple rule:** a problem with **one tube** means put it aside and carry on. A doubt about **the whole system**
means stop everything.

## Can it be undone?

Every step is one of three kinds:

| Kind | Example | What the boss may do |
|---|---|---|
| **Safe to repeat** | Looking again | Repeat it |
| **Can be undone** | A tube placed badly: pull it out and place it again | Undo it and try again |
| **Cannot be undone** | Liquid spilled; a tube already used in the next step of the job | Never try again by itself. Stop and call a person. |

## Hard lines: stop everything

For these, there is no trying again. The robot:

- puts down any tube it holds, if it can do so safely;
- moves the arm to its safe home position;
- turns the warning light red;
- sends a message to a person.

The hard lines:

1. **A person comes into the work area.** (The safety system already does this.)
2. **Liquid is outside a tube, or a tube is broken.** This cannot be undone, and the samples may be spoiled.
3. **A tube is lost:** it fell, and the camera cannot find it.
4. **The robot does not know which rack or slot is which,** and looking again does not help.
5. **A tube is stuck,** and it cannot be freed without pushing too hard.
6. **Problems keep happening:** for example, 2 tries on the same tube failed, or 3 of the last 10 tubes had a
   problem. Then something bigger is wrong: a camera moved, a sensor is broken, or the rack moves too wildly.
7. **A sensor or a camera stops working,** or gives numbers that cannot be true.
8. **There is no safe place to put a tube aside:** the spare holder is full.

## Each failure: how we notice it, and how we fix it

### 1. The tube is not fully down, or it leans

- **How we notice:** the robot never felt the tube touch the bottom. Or the tube's top is too high. Or the camera
  sees it leaning.
- **Fix:**
  - Still holding it: lift it 1-2 cm, wait until the rack is still, and go in again.
  - Already let go: grip it again from the top, pull it out, and place it again.
- **Cannot fix:** the tube is stuck (hard line 5), or it spilled (hard line 2).

### 2. The tip hits the edge of the hole

- **How we notice:** a push up, before the tube is deep enough. The wrist camera sees it too.
- **Fix:** nothing has changed yet. Go up, line up again, and try again. The insertion model already does this by
  itself.
- **Extra:** after 2 hits, check the tube in the fingers. A hard hit can turn it (failure 3).

### 3. The tube slips in the fingers

- **How we notice** (any one is enough):
  - the wrist camera sees that the tube sticks out more or less below the fingers;
  - the fingers closed a bit more or less than before;
  - the tube touches the bottom too early or too late. This works even without a wrist camera.
- **Fix:** put the tube down (in the slot, or in the spare holder), open the fingers, and grip it again at the
  right height.

### 4. A tube next to the slot is knocked

- **How we notice:** compare a picture of the tubes next to the slot, before and after placing. Did one move, lean
  or sink?
- **Fix:**
  - Leaning, but still in its slot: push it back in, the same as failure 1.
  - Fell out, and lies on the rack or the table: picking a lying tube is hard. Try it if the camera sees it
    clearly. If not, call a person.
  - Spilled: cannot be fixed. Mark the tube, and stop everything (hard line 2).

### 5. Picking goes wrong

- **How we notice** (check 1, after picking):
  - the fingers closed too far: there is no tube;
  - the fingers did not close far enough: the tube is held badly;
  - after lifting, the force sensor does not feel the tube's weight;
  - the wrist camera sees the tube tilted.
- **Fix:**
  - Held badly: put it back in the same slot, and pick again.
  - Fell back into its slot: pick again.
  - Fell somewhere else: the camera looks for it. Standing and in reach: pick it. Lying down: try, or call a
    person. Not found: stop everything (hard line 3).

### 6. The force limit stops the arm with the tube half in

- **How we notice:** the force limit itself.
- **Fix:**
  1. Hold still.
  2. Go soft sideways, so the arm moves with the rack.
  3. Wait until the rack stops.
  4. If the tube is nearly at the bottom, push it gently down. If not, pull it straight up, slowly.
  5. Once the tube is free, try again.
- **Cannot free it** without pushing too hard: open the fingers and leave the tube in the rack. A stuck tube with
  the arm away is safer than the arm pulling on it. Then stop everything (hard line 5).
- **The force limit stops the arm twice in a short time:** stop everything (hard line 6).

### 7. Liquid spills from tubes already in the rack

- **How we notice:** hard. The camera may see drops on the rack, or less liquid in a tube when it compares the
  before and after pictures.
- **Fix:** none. It cannot be undone. Mark the tubes, and stop everything (hard line 2).
- **Honest note:** the real answer is outside recovery: caps on the tubes, or a rack that does not jerk.

### 8. Wrong slot or wrong rack, without the robot knowing

- **How we notice:** this mistake is silent, so extra checks must find it:
  - **before every placing:** does the camera agree with the map? Is the slot empty? Is this the right rack (its
    shape, and which slots have tubes)?
  - **after every placing:** check the map again;
  - **now and then (check 4):** look at all the racks and compare them with the map.
- **Fix:** if it is found in time, pick the tube from the wrong slot and place it in the right one.
- **Cannot fix:**
  - the wrong tube was already used in the next step of the job (for example, liquid was added to it): mark both
    tubes, and stop everything;
  - two racks that look the same were swapped, and their tubes are in the same slots: nothing can notice this.
    It is a loophole. Only marks on the racks, or cameras that see everywhere, could fix it.

## All failures in one table

| # | Failure | How we notice | Can it be undone? |
|---|---|---|---|
| 1 | Not fully down, or leaning | Depth, force, camera after placing | Yes: push in again, or pick and place again |
| 2 | Tip hits the edge | Force, wrist camera | Yes: go up, try again |
| 3 | Slip in the fingers | Wrist camera, finger opening, bottom felt at the wrong height | Yes: grip again |
| 4 | Tube next to it knocked | Before/after picture | Partly: leaning yes, lying maybe, spilled no |
| 5 | Picking goes wrong | Finger opening, weight, wrist camera | Mostly |
| 6 | Force limit stops the arm | The limit itself | Partly: free it, or leave it and stop |
| 7 | Spill from the rack jerking | Before/after picture (hard) | No |
| 8 | Wrong slot or rack | Map checks before and after | Yes if found early. No if the tube was already used, or if same-looking racks were swapped. |

## Still to decide

- **Numbers:** 2 tries per tube? Stop everything after 3 problems in the last 10 tubes?
- **Spill:** should a spill always stop everything, or only mark the tube?
- **The spare holder:** where it is, and how many tubes it holds.
