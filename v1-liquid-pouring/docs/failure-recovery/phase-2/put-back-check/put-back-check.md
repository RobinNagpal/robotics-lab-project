# Phase 2: the Put-Back Check

## In short

- At the end of the job, the robot puts the two tubes back: the **source** into its own cell in the source
  rack, the **receiver** into a cell of the destination rack, or of the **check rack** if the boss marked a
  problem during the pour.
- The put back (old Step 3 code) sometimes goes wrong: a tube in a wrong cell, not fully down, or left
  somewhere else. Until now only the simulator knew.
- Now, once both arms are back home, the robot takes **one picture with the overhead camera** (the camera
  Step 0 already uses: no new camera) and checks that every tube stands where it should.
- **No new model.** Step 0's trained detector finds the tubes; a simple rule compares. The check never asks
  the simulator anything.
- If something is wrong, the boss writes down what (rule **R28**), stops, and calls a person. It does not try
  to fix it.

## Words

| Word | Meaning |
|---|---|
| **Source** | the tube poured **from**. Arm B puts it back in its own cell |
| **Receiver** | the tube poured **into**. Arm A puts it in the destination rack, or the check rack |
| **Check rack** | the red rack where tubes with a problem go, so a person can find them |
| **Overhead camera** | the camera high above the middle of the table, looking straight down. Step 0 uses it to find everything at the start |
| **Step 0's detector** | the network trained in Step 0 (YOLO11-seg) that outlines every tube and rack in the overhead picture |
| **Top** | the point at the top of a tube: where it is (x, y) and how high it is above the table, from the depth picture |
| **Lean** | how far a tube tips from straight up |

## The camera sees everything

After the put back both arms are folded at home, at the two edges of the picture. All four racks, the
check rack too, are fully in view, and nothing stands in front of them:

![The overhead picture after a put back](images/overhead-view.png)

On three real runs Step 0 found all 4 racks and all 6 tubes, each tube's top within 2 mm of its true place and
1.5 mm of its true height. The tray and the waste beaker were never in Step 0's training; it did not take them
for tubes.

## Where each tube should be

The robot knows this itself, without the simulator:

| Tube | Should be | Known from |
|---|---|---|
| The source | its own cell, where it stood before the job | the overhead picture before the job |
| The receiver | the cell the put back chose in the destination rack, or in the check rack | the put back's own plan (the check rack stands at a fixed, known place) |
| Every other tube | where it stood before the job (nobody moved it) | the overhead picture before the job |

## The rule

For each place, the robot looks for a tube's top near it:

1. **Near the cell's centre.** A tube in its cell does not stand quite straight: it rests against the side of
   the cell. In 279 real put backs (all in their cells) sources leaned 5.5 degrees in the middle and up to 7.8.
   The cell stops a tube at about 8 degrees, and 8 degrees moves a tall tube's top a long way: so the top may
   be off the cell's centre by 5 mm plus what an 8 degree lean moves it (19 mm for a 100 mm tube, 26 mm for
   150 mm, 33 mm for 200 mm). Further off, it leans more than a cell allows, or it is not in that cell.
2. **At the right height.** The top must be at most **2 mm higher** than before the job (higher: the tube is
   not fully down) and at most **4 mm lower** (lower: it has fallen; a lean lowers the top 2 mm at most).
3. **Nothing else.** Any tube seen that is near no place is a tube where none should be: in a wrong cell,
   lying on the table or across a rack, or still in a hand.

**Why 2 mm:** tubes standing right were at most 1.2 mm off in height (1,417 tubes in the test); tubes resting
on the rack between two cells sat 3.1 to 4.7 mm high.

### One change to how Step 0 places a tube

Seen from above at an angle, a tall tube leans across a short tube in the next cell, so the tall tube's
pixels fall inside the short tube's outline too. Step 0 takes the highest points of an outline as the top, so
it put the short tube at the tall one's top, in the wrong place (left, top: the short tube's mark sits between
the two):

![A short tube next to a tall one](images/short-next-to-tall.png)

The check leaves out every pixel that is inside two tube outlines. On 200 scenes in v1's own layout, false
alarms went from 14 to 4. (The same mistake in Step 0's first picture is why the put back sometimes puts the
source into a wrong cell: it plans "its own cell" from that picture. That is why the check judges the source
by where it really stood, not by the put back's plan.)

## Results

### Quick test: 260 job ends made on purpose

Each scene is a v1 scene with both arms at home and the receiver set by hand where the put back would leave
it, right or wrong on purpose (about 1 second a scene instead of 2.5 minutes for a whole run). The simulator
only grades: is the receiver in its cell (bottom within 5 mm of the centre, under 8 degrees, fully down:
Step 3's own test), and is every other tube still where it stood?

| Made on purpose | Scenes | Really wrong | Caught | Missed | False alarms |
|---|---|---|---|---|---|
| Right: in its cell, leaning up to 7 degrees as real put backs do | 100 | 2 | 0 | 2 | 2 |
| Let go 10 mm too high | 20 | 0 (it fell in) | | | 0 |
| Let go 4 to 16 mm off the centre | 20 | 10 (resting on the rack between cells) | **10** | 0 | 0 |
| Let go leaning 5 to 15 degrees | 20 | 4 | 1 | 3 | 0 |
| In the next cell | 20 | 20 | **20** | 0 | 0 |
| Lying on the table | 20 | 20 | **20** | 0 | 0 |
| Lying across a rack | 20 | 20 | **20** | 0 | 0 |
| Gone (still in a hand, or lost) | 20 | 20 | **20** | 0 | 0 |
| Another tube knocked over onto the table | 20 | 20 | **20** | 0 | 0 |

- **All 5 missed were tubes leaning 8 to 9 degrees, fully down in their own cell**, as far as the cell lets
  them. Step 3's own test calls 8 degrees the limit; real put backs reach 7.8. We count these as at the limit,
  not as real failures.
- **The 2 false alarms (of 144 right scenes)** are the short-next-to-tall mistake again, this time in the
  picture before the job: a tube nobody moved was read in the wrong place before, and in the right place after.

Pictures (a ring where each tube should be: green right, red wrong; a yellow dot on each tube found):

| Right: the receiver in the check rack | The receiver lying on the table |
|---|---|
| ![](images/right.png) | ![](images/on-the-table.png) |
| **In the next cell** | **Not fully down (3.7 mm high)** |
| ![](images/wrong-cell.png) | ![](images/not-fully-down.png) |

### Live test: 10 whole runs (Phase 2 watchers, medium tubes)

| Runs | Simulator's grade | The check |
|---|---|---|
| 4: three normal pours, and a lip jump of 6 mm (receiver to the check rack) | right | **right, no alarm** |
| 5: a normal pour on seed158, the turn, the slide and the big spill on seed153, the lip jump on seed158 | **wrong**: the source not in its own cell (all 5), the receiver not in its cell (seed158) | **all 5 caught** |
| 1: a turn in the fingers on seed154 (receiver to the check rack) | source and receiver right | **alarm** |

- **Every put back that really went wrong was caught.** All 5 were the old Step 3 problem (the source put into
  another cell, or not into a cell at all); on seed153 it happened in every run where the boss had stopped the
  pour, not in the normal one.
- **The one alarm on a right run:** the whole source rack had been knocked during the job and stood turned a
  few degrees; all three tubes in it leaned 6 to 7 degrees with it. They were still in their cells, but the
  tall one was read wrongly from above. A rack that moved is worth a person's look, but by the job's own
  measure this is a false alarm.

![The source rack, knocked and turned](images/rack-turned.png)

### Videos

- [videos/right-live.mp4](videos/right-live.mp4) (seed154): a normal job; at the end the check's picture,
  every ring green.
- [videos/caught-live.mp4](videos/caught-live.mp4) (seed158): the put back leaves the receiver outside its cell
  and the source in another cell; the check finds both (R28), red rings in its picture.

The check's picture is at the bottom, left of the tray camera's, for the last 3 seconds.

## Left for later

- **A tube leaning just over 8 degrees** in its own cell passes; the rule cannot tell 8 from 9 degrees from the
  top alone.
- **A short tube next to a tall one** is still sometimes read in the wrong place (about 2 jobs in 100): a false
  alarm, so a person is called for nothing. A small "seated / not seated" network on a picture of each cell
  could remove these; not built (no need yet).
- **A rack knocked and turned** gives an alarm even when its tubes are still in their cells.
- Only medium tubes in the live test (as the other Phase 2 watchers).

## How to run

From `step-4-failure-recovery/`:

```bash
make placed-test                       # the quick test: 260 job ends, about 5 minutes at 4 workers
pixi run python -m recovery.run --watchers phase2 --modes on --cases normal --starts seed154_size150
```

The check runs by itself after every put back with `--watchers phase2`, and in the whole job
(`recovery.job`, see [whole-job.md](../whole-job/whole-job.md)). The code is in
`step-4-failure-recovery/placed/`: `look.py` (the overhead picture and Step 0), `check.py` (where each tube
should be, and the rule), `live.py` (in the run), `evaluate.py` (the quick test). In the boss: rule R28
(`recovery/boss.py`); the put back notes the cell it chose for each tube (`recovery/putaway.py`).
