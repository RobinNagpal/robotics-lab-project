# Phase 2, Watcher 1: the Spill Watcher

## In short

- When balls miss the receiver, they fall into a **tray** under the pouring point.
- In Phase 1, the robot asked the simulator how many balls were in the tray. A real robot can't do that.
- Now a **new camera** looks at the tray, and a **small network** counts the balls in its picture.
- The boss uses that count with the same rules as before.

## Words

| Word | Meaning |
|---|---|
| **Source** | the tube we pour **from**. Arm B holds it and tips it |
| **Receiver** | the tube we pour **into**. Arm A holds it still |
| **Tray** | a flat green tray on the table under the pouring point. Balls that miss land in it |
| **Check rack** | the red rack where a tube with a problem goes, so a person can look at it |
| **Tray camera** | the new camera. It looks only at the tray |
| **Network** | a small program that learned from examples to count the balls in the tray picture |
| **New balls** | balls that fell into the tray during **this** pour |

## What the watcher does

Every 0.2 seconds, it counts **all** the balls in the tray.

The tray may already have balls from an earlier pour. So the boss looks at the **new balls**:

> new balls = balls in the tray now − balls in the tray before this pour started
>
> Example: 3 balls were already there. Now the network counts 7. So 7 − 3 = **4 new balls**.

Then the boss decides:

| What the watcher sees | What the boss does |
|---|---|
| 2 or more new balls within 1 second | balls are missing right now: tip back, line up again, go on |
| new balls stay at 2% of the tube or less (3 balls in a medium tube, 4 in a large one) | small spill: write it down, finish the pour |
| new balls go over 2% | big spill: stop at once, put the tubes back, receiver to the check rack, call a person |

## Which camera

The cameras we already had can't see the tray well:

| Camera | Balls it saw (of 8) | Problem |
|---|---|---|
| Pour camera | 0 | it looks at the receiver from the side; the tray is below the picture |
| Overhead camera | 4 | the two arms hide half the tray |
| Front camera | 6 to 7 | only for people to watch; a real lab would not have it; each ball is a tiny dot |

So we added **one new camera** for the tray.

### Where we put it

We tried **360 places** around the tray. For each place we checked:

- how much of the tray it can see while the arms are pouring;
- how many of the spilled balls it can see;
- that no arm comes within 10 cm of it.

| Place | Tray it can see | Balls it can see | Closest arm |
|---|---|---|---|
| **Front left corner, looking down at 60° (chosen)** | **97%** | **92%** | 29 cm |
| Back right corner, looking down at 60° | 94% | 89% | 22 cm |
| Straight above the tray | 40% | 33% | 20 cm |

Straight above is the worst: the arms and tubes are right over the tray. From the corner, the camera looks
under the arms.

The three places at the same moment (14 balls in the tray):

![The three camera places compared](images/camera-places-compared.png)

Where the tray camera is (red box), on a pole at the table's corner, and where it looks (red line):

![Where the tray camera is](images/where-the-tray-camera-is.png)

- It stands 87 cm above the table. No arm came closer than 12 cm to its pole.
- It is zoomed in, so each ball is about 10 to 12 pixels wide.
- The watcher uses only the part of the picture inside the tray. A ball that rolls off onto the table does not
  count.
- It can't see about 7% of the balls: those behind a gripper or a tube, or under other balls in a pile. With
  3 balls or fewer, it saw all of them in our tests.

## Three ways to count spilled balls

| Way | How it works | Good | Bad |
|---|---|---|---|
| **Weighing scale under the tray** | every ball weighs the same, so weight tells the count | the simplest and most exact; no camera, no training. **The best choice for a real lab** | it can't tell a ball from something else that falls |
| **Colour rule** | count the pixels that have the ball's colour | no training | only works if we know the colour beforehand; the racks are blue too |
| **Small network (what we use)** | learned from pictures of balls of many colours | any ball colour | needs examples and training |

**Why a small network and not YOLO?** YOLO is a big detector made for many kinds of objects in busy photos.
Here we have one kind of object (a small ball), on a plain tray, from a camera that never moves.

- Our network is about **9 times smaller** than the smallest YOLO, so it trains in 15 minutes on this Mac.
- It counts balls that touch or lie in a pile more easily than a detector that must draw one box per ball.

We did not train YOLO to compare. The small network was already good enough.

**Different colours:** the balls were a different colour in most training pours. So the network learned "a
small round thing on the tray", not "a blue dot". It should still work if the liquid changes colour.

## The examples it learned from

The simulator made the examples, so it gave the right answer for every picture. Nobody had to label anything.

| | |
|---|---|
| Pours | **60**: 40 to learn from, 10 to check while learning, 10 to test (scenes it never saw) |
| Pictures | **5,693**, one every 0.25 seconds |
| Time to make | 10.5 minutes |
| Kept where | `step-4-failure-recovery/data/spill/` (not in git, not in the docs) |

What changed from pour to pour:

- **Ball colour:** blue in 24 pours, other colours in the rest (not green, which nothing could see on a green
  tray).
- **Balls already in the tray:** in 31 pours, 1 to 12 balls were already there at the start. This teaches the
  "3 already + 4 new = 7" case.
- **The spill:** none, a small push of the lip, a sudden tip, or the receiver jumping sideways. At the end, the
  tray had 0 to 67 balls.

## How the network counts

It looks at the tray picture and **puts a small mark where it thinks each ball is**. Then it **adds up the
marks**. That is the count.

Because it counts ball by ball, 7 balls is no harder than 3.

- Size: 0.29 million numbers (weights). Learned from scratch.
- Training: 15 minutes on the Mac's graphics chip.
- We trained it twice. The first try was better (off by 0.50 balls on the checking pours; the second try 0.66),
  so we kept the first.

## Test results (10 pours it never saw)

**Each picture:**

| Balls in the tray | Exactly right |
|---|---|
| 0 | **98%** |
| 1 to 3 | **93%** |
| 4 to 7 | 39% (usually off by 1) |
| 8 or more | 42% (usually off by 1) |

With 4 or more balls it is often off by one. Much of that is balls the camera can't see (behind a tube or
under another ball).

**Each pour, as the boss uses it:**

- **Small or big spill: right in all 10 pours.** In one pour, 3 balls were already in the tray and 18 more fell
  in. It read 17 new: still a big spill, so still the right decision.
- **New balls exactly right in 8 of 10 pours.**
- **One false alarm:** for a moment it saw 1 new ball when there were none. The boss would only write that down.
- It counted balls of 6 other colours (pink, grey, brown, purple, dull red, light blue) as well as blue.

Only 1 of the 10 test pours had a big spill, so the "big spill" decision was tested only once here. The live
test below adds more.

## In the live pour (16 Dec)

The boss now uses the tray camera in the real pour. Every 0.2 seconds the network counts the tray, and the boss
uses the new balls with the rules above. (Switch: `--watchers phase2`. Without it, the pour works as in
Phase 1.)

**Small test:** 12 runs on 4 medium scenes, about 15 minutes. All the runs are in the table on the
[tube in the fingers](../tube-in-fingers/tube-in-fingers.md#in-the-live-pour-16-dec) page. What the spill
watcher saw:

| Runs | Tray camera: new balls | True new balls | What the boss did |
|---|---|---|---|
| normal pour, 4 scenes | 0 | 0 | nothing (no false alarm) |
| big spill, 2 scenes | 15 and 16 | 23 and 30 | big spill: stop, receiver to the check rack |
| small spill (this scene spilled nothing) | 0 | 0 | nothing |
| lip pushed away; turn (2); slide | 1 each | 1 each | small spill: written down |
| tube falls out | 38 | 78 | the drop rule had already stopped everything |

- **Every decision was right.** No false alarms in the normal pours.
- **With big spills it counts too few.** Balls lie in piles, some hide behind the tubes, and some roll off the
  tray onto the table. This does not matter: 15 is far over the limit of 3.
- **The big spill was stopped right after the pour, not during it.** The sudden tip throws all the balls out in
  less than a second, while Arm B is already tipping back. The result is the same: no top-up, receiver to the
  check rack.

**Video:** [videos/big-spill-live.mp4](videos/big-spill-live.mp4). The tray camera's picture is at the bottom
right, and its count ("tray camera: N new") is in the yellow line.

## How to run

From `step-4-failure-recovery/`:

```bash
make spill-data    # make the examples: 60 pours, about 11 minutes
make spill-train   # train the network, 15 minutes
make spill-test    # test it on the 10 test pours
# the live pour with the Phase 2 watchers:
pixi run python -m recovery.run --watchers phase2 --cases 3-spill-big --starts seed154_size150 --modes on
```

The trained network is not kept in git: run `make spill-data` and `make spill-train` once before the live pour.
`make phase2-test` runs the small live test (12 runs, about 15 minutes).

The code is in `step-4-failure-recovery/spill/`. `live.py` is the watcher in the live pour. The camera itself is
in `recovery/scene.py`.
