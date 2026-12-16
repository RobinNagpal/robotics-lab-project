# Phase 2, Watcher 1: the Spill Watcher

v1 is a simulated lab task. Two robot arms pour "liquid" (small 7 mm balls) from one test tube into another. Balls
that miss fall into a **tray** on the table under the pouring point.

In [Phase 1](../../phase-1/phase-1.md) the spill watcher cheated: it asked the simulator how many balls lay in the
tray. A real robot can't do that. In Phase 2 a **new camera looks at the tray**, and a **small neural network**
counts the balls in its picture, live, all through the pour. The boss and its rules stay as in Phase 1.

## Words used on this page

| Word | Meaning |
|---|---|
| **Source** | the tube poured **from**. Arm B holds it and tips it |
| **Receiver** | the tube poured **into**. Arm A holds it still |
| **Tray** | a shallow green tray on the table under the pouring point. Balls that miss land in it |
| **Check rack** | the red rack where a receiver with a problem goes, for a person to look at |
| **Spill** | new balls in the tray during this pour. 2% of the tube or less (3 balls medium, 4 large) is **small**; more is **big** |
| **Tray camera** | the new camera for this watcher, zoomed in on the tray |
| **Network** | the small neural network that counts the balls in the tray camera's picture |

## Why a spill watcher

- A spill is the failure a person notices first, and a big one must stop the job.
- Every ball in the tray is one ball missing from the receiver, so the count also explains a "too little" result.
- It is the simplest picture problem of the four Phase 2 watchers: small round balls on a plain tray.

## What the watcher must do

It says **how many balls are in the tray** for every picture, all through the pour. The tray may already hold
balls from an earlier spill, so the boss works with the **new** balls:

> **new balls = the count now − the count just before this pour began**
>
> Example: 3 balls were already in the tray. During this pour 4 more fall in. The network reads 7, so 7 − 3 =
> **4 new**. The boss judges the 4, not the 7.

The boss uses the new balls with the same rules as Phase 1:

| What the watcher sees | What the boss does |
|---|---|
| new balls go up by 2 or more within 1 s (balls are missing the receiver right now) | stop tipping, make it safe, line up again, carry on (R11) |
| new balls stay at 2% of the tube or less | small spill: write it down, finish the pour (R21) |
| new balls go over 2% | big spill: stop, put the tubes back, receiver to the check rack, call a person (R22) |

One change from Phase 1: Phase 1 checked for a big spill only after the pour. Now the count is live, so the boss
can stop **as soon as** it goes over 2%.

## Which camera, and where

The cameras we already had can't do this job (measured with 8 balls in the tray, both tubes at the pouring point):

| Camera | Balls seen (of 8) | Why not |
|---|---|---|
| Pour camera | 0 | it looks level with the receiver; the tray is below its picture |
| Overhead camera | 4 | the two arms cover half the tray; a ball is about 3 x 3 pixels |
| Front camera | 6 to 7 | only for people watching; a real lab would not have it; a ball is about 2 x 2 pixels |
| Wrist cameras | 0 | they look along the fingers, not down at the tray |

So we add **one new camera, the tray camera**, zoomed in on the tray.

### How we chose its place

We recorded 6 Phase 1 runs with spills (small spill, big spill, lip moves away, too much; large and medium
tubes), with the position of everything every 0.1 s. Then we tried **360 places** all round the tray, at 5
heights and 3 distances, each pointed at the tray and zoomed in until the tray filled the picture. For each place
we measured, during the 246 moments when the source was tipped over the tray:

- how much of the tray floor it can see (arms and tubes get in the way);
- how many of the balls really lying in the tray it can see (356 balls over those moments);
- how close the arms come to it during the pour and the put-back. Places an arm comes within 10 cm of were not
  allowed: 91 of the 360 passed.

| Place | Tray floor seen (average / worst moment) | Balls in the tray seen | Closest arm |
|---|---|---|---|
| **Chosen: front left corner, looking down at 60 degrees** | **97% / 96%** | **92%** | 29 cm |
| Back right corner, looking down at 60 degrees | 94% / 85% | 89% | 22 cm |
| Straight above the tray | 40% / 31% | 33% | 20 cm |

The three places at the same moment of a big spill (14 balls in the tray):

![The three camera places compared](images/camera-places-compared.png)

Straight above is the worst place: both grippers and the tubes are right over the tray during the pour. From a
corner, looking in at 60 degrees, the camera sees under the arms.

Where the tray camera stands (red box), on a pole at the table's front left corner, and where it looks (red line):

![Where the tray camera is](images/where-the-tray-camera-is.png)

**The tray camera:**

- 87 cm above the table, over the front left corner (on Arm B's side, near the destination rack), 1 m from the
  tray's middle, looking down at 60 degrees. In these 6 runs no arm came within 12 cm of its pole.
- A narrow lens (16 degrees), 640 x 480 pictures: 0.6 mm per pixel at the tray, so a ball is about **10 to 12
  pixels** across.
- The camera and the tray never move, so the tray is always in the same place in the picture. The watcher cuts
  out a box round the tray, halves its size (320 x 240), and blacks out everything outside the tray's outline.
  A ball that rolls off onto the table is not in the tray.
- What it can't see: about 7 to 8% of the balls in a spill, behind a gripper or a tube, or under other balls
  in a pile. With 3 balls or fewer in the tray, none were hidden in the test pours.

## Three ways to count the spilled balls

| Way | How | Good | Bad |
|---|---|---|---|
| **Weighing scale under the tray** (no model) | each ball adds the same weight; weight ÷ one ball's weight = the count | the simplest and most exact; no camera, no training. **In a real lab, the best choice** | no picture: it can't tell a ball from a dropped cap |
| **Colour rule** (no model) | count the pixels of the ball's colour on the tray | no training | works only for a colour we know beforehand; the racks are blue like the balls; a new liquid colour means a new rule |
| **Small custom network** (chosen) | trained on pictures of balls of many colours | any ball colour; learns shadows, arms and tubes in the way | needs a dataset and training |

**Why a small custom network and not YOLO.** YOLO is a big general detector, built to find many kinds of
objects in busy photos. Here there is one kind of object (a small round ball) on one plain background, from a
camera that never moves. A small network made for this one job:

- has 0.29 million weights (the smallest YOLO has about 2.6 million), so it trains in 15 minutes on this Mac and
  runs every 0.1 s without trouble;
- counts directly, even when balls touch or lie in a pile, where a box detector struggles to draw one box each;
- is easy to understand and change.

We did not train YOLO to compare; the small network already does what the rules need (see Results).

We also kept the network colour-blind on purpose: the balls are a different colour in most of the training
pours, so it learns "a small round thing on the tray", not "a blue spot". Later balls of another colour should
still be counted.

## The dataset

Made by the simulation, so every picture comes with the right answer for free: no hand labelling.

| | |
|---|---|
| Pours | **60**: 40 to train on, 10 to check while training, 10 to test (scenes the network never saw) |
| Scenes | the saved Step 1b ends from Step 2 (train seeds 100–139, check 140–149, test 150–159) |
| Pictures | **5,693**, one every 0.25 s of each pour, from the move in to 1 s after the pour |
| Time | 10.5 minutes at 4 workers |
| Saved where | `step-4-failure-recovery/data/spill/` (185 MB, not in git, not in the docs) |

What changes from pour to pour, so the network sees many kinds of trays:

- **Ball colour:** 24 of 60 pours blue as usual; the rest any other colour (red, yellow, purple, grey, white...),
  except green like the tray, which nothing could see.
- **Balls already in the tray:** 31 of 60 pours start with 1 to 12 balls already lying in it, as after an earlier
  spill. This teaches the network to count **all** the balls, so "3 already + 4 new = 7" works.
- **The spill:** none (14 pours); the lip pushed 1.5 to 4.5 mm aside for a moment (17); a sudden tip (19); the
  receiver jumps 3 to 6 mm and stays, for big spills (10). The pours ran with no recovery, so a spill runs its
  course: the tray held 0 to 67 balls at the end of a pour.
- **The target:** 35 to 65%, so the arms are in different places and cast different shadows.

For each picture we keep: the picture, the true number of balls in the tray, how many of them the camera can
see, and where each ball is in the picture.

One pour (a check pour) was stopped at the start: the two grippers touched on the way in. This is an old Step 2
problem, not new; that pour gave only 5 pictures.

## The network

The network looks at the tray picture and **draws a dot where it thinks each ball is**. Each dot is a small blob
that adds up to exactly 1, so **the count is the sum of all the dots**. This is why it counts 7 as easily as
3: it counts ball by ball, it doesn't guess a number from the whole picture.

- Input: the tray picture, 320 x 240, black outside the tray.
- Seven small layers of 3 x 3 filters; two of them halve the picture's size; the last ones look a bit further
  round each place, so a ball half hidden by a tube can be told from a shadow.
- Output: the dot map, 80 x 60 (a quarter of the picture's size). The sum is the count.
- 0.29 million weights. Trained from scratch (no pretrained weights).
- What it learns from: the true dot map (the simulator knows where every ball is) and the true count.

## Training

On the Mac's GPU, batch 16, 15 minutes each. The checking pours choose the best moment of each run.

| Run | What changed | Error on the checking pours (balls per picture) | Kept |
|---|---|---|---|
| **first** | learning rate fixed at 0.001 | **0.50** (best of 19 rounds) | **yes** |
| decay | the learning rate falls smoothly to 0 over the 15 minutes | 0.66 | no |

In both runs the error on the training pictures kept falling, but on the checking pours it stopped getting
better after about 10 minutes and jumped up and down. The network starts to learn the 40 training pours by
heart. More pours would help more than more training (see "Next").

## Results on the test pours

10 test pours on scenes the network never saw, 936 pictures.

**Every picture:**

| Balls in the tray | Pictures | Exactly right | Average error (balls) |
|---|---|---|---|
| 0 | 411 | **98%** | 0.03 |
| 1 to 3 | 182 | **93%** | 0.15 |
| 4 to 7 | 147 | 39% | 0.69 |
| 8 or more | 196 | 42% | 0.78 |
| **All** | 936 | 76% (97% within 1 ball) | 0.31 |

Up to 3 balls it is almost always right; that is the range that decides small or big spill (the limit is 3 or 4
balls). With 4 or more it is usually off by one. Much of that is balls the camera **cannot see**: with 4 to 7
balls in the tray, 0.6 balls per picture were hidden behind a gripper, a tube or another ball; with 8 or more,
1.4. With 3 or fewer, none were hidden.

**Every pour, as the boss would use it** (a reading every 0.25 s, the middle of the last 3, rounded; new balls =
the reading now − the reading before the pour):

| Test pour | Spill made | Ball colour | Already in the tray (true / read) | New balls (true / read) | Big spill? (true / read) |
|---|---|---|---|---|---|
| 1 | none | pink | 0 / 0 | 0 / 0 | no / no |
| 2 | sudden tip | blue | 0 / 0 | 0 / 0 | no / no |
| 3 | sudden tip | light blue | **3 / 3** | **18 / 17** | **yes / yes** |
| 4 | lip pushed | blue | 1 / 1 | 0 / 0 | no / no |
| 5 | lip pushed | blue | 0 / 0 | 0 / 0 | no / no |
| 6 | none | grey | 0 / 0 | 1 / 2 | no / no |
| 7 | none | blue | 5 / 4 | 0 / 0 | no / no |
| 8 | sudden tip | brown | 0 / 0 | 1 / 1 | no / no |
| 9 | receiver jumps | purple | 7 / 7 | 1 / 1 | no / no |
| 10 | sudden tip | dull red | 0 / 0 | 0 / 0 | no / no |

- **The boss's decision (small or big spill) was right in all 10 pours**, including pour 3 (3 balls already
  there, 18 new: read as 17 new, a big spill).
- **New balls exactly right in 8 of 10.** Pour 6 read 2 instead of 1; pour 7 read 4 balls already there instead
  of 5 (one hidden), but the new balls were still right (0), because the same hidden ball is missing from both
  readings.
- **One false alarm:** in pour 10 the reading once showed 1 new ball for a moment when there were none. For the
  boss that is a "small spill, write it down": no harm.
- It counted balls of 6 other colours (pink, grey, brown, purple, dull red, light blue) as well as the usual blue.

**What this test can't tell us yet:** only 1 of the 10 test pours had a big spill, so the big-spill decision is
checked on one example only. The test was on pictures; the network has not yet run inside the live pour.

## Next

- **More pours, if needed:** the network learned the 40 training pours by heart; about twice as many pours
  (20 more minutes of recording), with more big spills, should help most with 4 or more balls and give the test
  more big spills.
- **In the loop:** use the network instead of the simulator's count in the Phase 1 session; run Phase 1's spill
  cases (small spill, big spill, lip moves away) and some normal pours; check the boss makes the same decisions;
  one or two videos.
- Then the next watcher (the tube in the fingers).

## How to run

From `step-4-failure-recovery/`:

```bash
make spill-data    # the dataset: 60 pours, about 11 minutes at 4 workers
make spill-train   # train the network, 15 minutes
make spill-test    # score it on the test pours
```

The code is in `step-4-failure-recovery/spill/`: `camera.py` (the tray camera's picture), `record.py` (the
dataset), `data.py`, `net.py`, `train.py`, `evaluate.py`. The tray camera itself is in `recovery/scene.py`.
