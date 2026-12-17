# Phase 2, Watcher 3: the Lip Watcher

## In short

- While pouring, the **lip** (the edge of the tube where the balls come out) must stay over the receiver's
  opening, at a planned place. If it moves off, balls miss.
- In Phase 1, the robot asked the simulator where the lip and the opening were. A real robot can't do that.
- Now **two cameras** look at the lip from two sides: the pour camera we already had, and **one new camera**.
- A **small network** finds two points in each camera's picture: the lip, and the centre of the opening.
- From the two pictures, simple maths gives the lip's place in **all three directions**, in mm.

## Words

| Word | Meaning |
|---|---|
| **Source** | the tube we pour **from**. Arm B holds it and tips it |
| **Receiver** | the tube we pour **into**. Arm A holds it still |
| **Lip** | the point of the source's opening nearest the receiver: where the balls leave |
| **Opening** | the top of the receiver, where the balls should go in |
| **Pour camera** | the camera from Step 2. It looks at the receiver from the side, level with it |
| **Lip camera** | the new camera. It looks at the lip from across the table, a little from above |
| **Network** | a small program that learned from examples to find the two points in a picture |
| **Template rule** | the simple way to compare with: no learning, it looks for a small picture of each point |

## What it measures

The lip's place compared with the centre of the opening, in three directions:

```
   seen from above

   source tube, tipped                 receiver's opening
   ════════════════●  lip               ╭─────────╮
   (Arm B holds it)          ▲          │    +    │   + = centre of the opening
                             │ sideways ╰─────────╯
                             ▼
          ◄──────────── along the pour ────────────►
          back towards Arm B          forward, over the opening
```

| Direction | Planned place | If it is wrong |
|---|---|---|
| **Along the pour**: on the line the tipped tube points along | 15 mm back from the centre, just behind the near edge | too far forward, the balls fly past the far wall; too far back, they hit the near edge |
| **Sideways**: across that line | in the middle | the stream lands next to the opening. The worst one: 5 mm off spills about 15% |
| **Height**: above the opening | 20 mm | lower, the two grippers can touch; higher, more splashing |

Like pouring from a jug into a glass: sideways is the jug to the left or right of the glass, along the pour is
the jug pushed further over the glass or pulled back towards you.

The boss uses the numbers in two ways:

- **To notice:** the lip more than 3.5 mm off its planned place (along and sideways together) means the stream
  is missing: tip back, line up again, go on (rule R10, as in Phase 1).
- **To fix:** lining up again moves the lip by exactly the difference the watcher measured.

## Why two cameras

One camera can't measure all three directions. The pour camera sees up and down (height) clearly, but a lip
moving **straight towards it or away from it** hardly changes its picture. That direction is half "along the
pour" and half "sideways". A second camera, looking from another side, sees exactly that direction. With two
cameras, a point found in both pictures has one place in the world, the way two eyes judge distance.

### Where the new camera is

The tray camera (Watcher 1) looks at the tray on the table; the lip is 25 cm higher, outside its picture. So we
needed a new camera. We tried **514 places** round the pouring point, in 6 scenes (medium and large tubes), at
every moment of the pour from 78 to 95 degrees of tilt. For each place we checked:

- how much of the opening and the lip it can see (an arm in the way blocks it; glass does not);
- whether falling balls pass in front of the lip;
- that no arm comes within 25 cm of it;
- that it looks from a direction at least 40 degrees away from the pour camera's.

| Place | Opening seen | Lip seen | Balls in front of the lip | Closest arm |
|---|---|---|---|---|
| **Across the table, 30° down, 1.05 m away (chosen)** | **all, always** | **always** | **never** | 58 cm |
| Higher on the tray camera's pole (1.1 m) | all, always | always | a third of the time | 45 cm |
| On the tray camera's pole, at its height (0.87 m) | about two thirds | always | a quarter of the time | about 30 cm |

At the tray camera's own height, Arm A's wrist hides part of the opening. Across the table, nothing is ever in
the way, and the camera looks from almost the opposite side to the pour camera (115 degrees round), which is
the best for measuring.

Where the lip camera stands (red), and the pour camera (blue):

![Where the lip camera is](images/where-the-lip-camera-is.png)

What the two cameras see during a pour (the yellow square is the part the watcher looks at):

![What the two cameras see](images/what-the-cameras-see.png)

- The lip camera has a narrow lens: its whole picture is 15 cm tall at the lip, 0.3 mm per pixel.
- The watcher looks at a fixed square round the place where the lip should be, in both cameras: 128 x 128
  pixels, about 0.6 mm per pixel. The cameras never move, and the receiver is always held at the same place
  (within 2 mm), so the square never needs moving.

## How it works

1. **In each camera's picture, the network marks two points:** the lip and the centre of the opening.
   It draws a small "heat map" for each point (hot where it thinks the point is), and the point is the middle
   of the hot spot. It can land between pixels, so it can be more exact than one pixel.
2. **Two pictures give the place:** each point marked in a picture is a line from that camera. Where the lines
   from the two cameras meet is the point's place. This is plain geometry: we know exactly where the cameras
   are, so nothing here is learned.
3. **The difference:** lip − centre of the opening − planned place = how far off the lip is, along the pour,
   sideways and in height.
4. **Smoothing:** the boss uses the middle of the last 3 readings, so one bad picture can't raise an alarm.

**Why this and not a network that gives the three numbers directly?** The geometry would have to be learned,
which needs more examples and is hard to trust. With points, we can also see which camera and which point went
wrong.

**Why not YOLO?** As for the spill watcher: we need two points, from cameras that never move. A small network,
trained from scratch, does this in a few minutes on the Mac.

## The examples it learned from

The simulator made the examples, so it gave the exact places for every picture. Nobody had to label anything.

| | |
|---|---|
| Pours | **60**: 40 to learn from, 10 to check while learning, 10 to test (scenes it never saw). 59 gave pictures (one could not move in) |
| Picture pairs | **2,627** (one picture from each camera): 1,789 to learn from, 475 to check, 363 to test. One pair every 0.2 seconds |
| Time to make | 6.5 minutes (4 pours at a time) |
| Kept where | `step-4-failure-recovery/data/lip/` (71 MB, not in git, not in the docs) |

What changed in each pour:

- **The lip moved off its place on purpose.** About every second it went to a new place: a quarter of the
  time the planned place, otherwise up to 6 mm along the pour and sideways, and from 3 mm lower to 5 mm higher.
  So in half the pictures the lip is more than 3.5 mm off: half the pictures should raise the alarm, half not.
- **The tilt** changed every 1 to 2 seconds, anywhere from 78 to 95 degrees, so there are pictures with no
  stream, a thin one, and a full one.
- **The receiver jumped** sideways (2 to 6 mm, failure 5) in 23 of the pours. With the lip moved as well,
  the lip was up to 11 mm off sideways.
- **Tube sizes:** large tubes in 39 pours, medium in 20.

4 pours went wrong near their end: the receiver was knocked in Arm A's fingers, or the lip ended up more than
12 mm off (more than the recording ever moves it). Their pictures are used only up to that moment.

## Results on pours it never saw

Two small networks, one per camera, the same design (0.21 million numbers each). Each was trained for 7
minutes on the Mac's graphics chip. On the checking pours they were off by about 0.1 pixel.

What the network marks on four test pictures (top: pour camera, bottom: lip camera). Red cross: the lip; green
cross: the centre of the opening; white circle: the true place:

![The network's marks on test pictures](images/test-marks.png)

**The lip's place, in mm** (363 picture pairs from the 10 test pours):

| | Along the pour | Sideways | Height |
|---|---|---|---|
| **Network**: average error | **0.06 mm** | **0.13 mm** | **0.05 mm** |
| Network: 95 of 100 pictures within | 0.12 mm | 0.32 mm | 0.13 mm |
| Template rule: average error | 5.5 mm | 9.1 mm | 4.9 mm |

**The alarm decision** (lip more than 3.5 mm off, along and sideways together), from each picture:

| | Right | Missed (lip off, no alarm) | False alarms |
|---|---|---|---|
| **Network** | **99.2%** | 2 | 1 |
| Template rule | 64.5% | 41 | 88 |

- **The network's 3 wrong decisions were all within 1 mm of the limit** (3.56 mm read as 3.49 mm, 3.54 as 3.50, and 3.08 as 3.86).
  Away from the limit it was right every time.
- **Its worst picture was 2.8 mm off**, sideways, in one pour, in the second before that pour went wrong (Arm B
  could not reach the next tilt, and the receiver was knocked a moment later).
- **Balls in front of the lip** happened in only 1% of the pour camera's pictures and never in the lip
  camera's. The network was just as exact then.
- **The template rule does not work here.** The source looks different at every tilt, and with balls in the
  stream, so one small picture of "the lip" often matches the wrong edge. Only the opening's centre in the lip
  camera (which always looks the same) was found well (1.2 pixels).

**Smoothing:** we planned to use the middle of the last 3 readings, so one bad picture can't raise an alarm.
In these tests that made it worse (87% right). The test pictures are 0.2 seconds apart and the lip was moved
at 2 cm a second, so the middle of 3 readings is up to 0.4 seconds old: up to 4 mm behind a moving lip. The
network is exact enough without it. In the live pour it reads every 0.1 seconds; whether to smooth at all is
decided there.

## In the live pour (17 Dec)

The boss now uses the lip watcher in the real pour (switch: `--watchers phase2`). Every 0.1 seconds it reads
both cameras. It raises the alarm (rule R10) when the middle of the last 3 readings says the lip is more than
3.5 mm off. To line up again, it moves the lip back by what the cameras measured. The pour camera's strip
(the level network's picture) now follows the opening the cameras found.

**Noticing works.** In a test of 15 runs on 4 medium scenes:

| Runs | What the watcher saw | What the boss did | As on 16 Dec (truth)? |
|---|---|---|---|
| normal pour, 4 scenes | the lip 0.4 to 1.3 mm off | nothing: **no false alarms**; 48.5 to 50% full | yes |
| small spill (lip pushed 2.5 mm) | 2.7 mm (true 2.8) | nothing (under 3.5 mm): 50% full | yes |
| big spill, 2 scenes | | stopped (tray camera) | yes |
| tube turns, 2 scenes | | stopped (finger opening) | yes |
| tube falls | | stopped everything | yes |
| **receiver jumps 6 mm**, 4 scenes | 3.7 to 4.6 mm; the alarm came 0.1 s later than with the truth, in all 4 | lined up again | **no**, see below |
| tube slides | 4.3 mm along the pour | lined up again | **no**, see below |

- **Live, the watcher was 0.2 to 0.3 mm from the truth in normal pours.** Just after a sudden jump it lags for
  0.2 seconds (the middle of 3 readings), so its largest error was 2.5 to 3 mm, for a moment.

**Lining up again with the cameras does not work well yet.**

| Receiver jumps 6 mm (4 scenes) | Pours that ended inside 48 to 52% |
|---|---|
| Lining up with the truth (as on 16 Dec) | **4 of 4** (at most 2 balls spilled) |
| Lining up with the cameras, measured and moved twice | 0 of 4 |
| Lining up with the cameras, moved once | 2 of 4 (one spilled 4 balls; in one the receiver was knocked out) |

What we found:

- **The cameras measure the lip right**, also during the line-up (within 0.2 mm of the truth).
- **The move is the problem.** At the pour, Arm B's hand rests against Arm A's fingers. Moving Arm B across
  drags Arm A a little, and the tube turns a few degrees in Arm B's fingers (2 to 9 degrees; the same happens
  when lining up with the truth). So the lip does not land where it was sent: 2 to 3 mm off after one move.
  Measuring and moving again made it worse.
- **Lifting the lip first** (up, across, down) was worse: the tube turned 27 degrees.
- Lining up with the truth also reads **how the tube now sits in the fingers** (its turn), and the arm uses
  that for the rest of the pour. The cameras see only the lip's place, not the tube's turn. Adding the tube's
  true turn to the camera line-up did not close the gap in a quick try, so the reason is not proven yet.

## Not done yet

- **Lining up again with the cameras** (see above). Choices: stop the pour when the lip is off (safe, like the
  tube in the fingers), or teach the network one more point on the tube so the cameras can also see its turn.
- With the cameras, the boss still uses the truth for where the opening is when the tube first moves in.

## How to run

From `step-4-failure-recovery/`:

```bash
make lip-data    # make the examples: 60 pours, about 7 minutes
make lip-train   # train the two networks, 7 minutes each
make lip-test    # test them, and the template rule, on the 10 test pours
```

The trained networks are not kept in git. The code is in `step-4-failure-recovery/lip/`: `geometry.py` (the
cameras and the maths), `record.py`, `net.py`, `train.py`, `rule.py` (the template rule), `evaluate.py`, `live.py` (the watcher in
the live pour). The camera itself is in `recovery/scene.py`.
