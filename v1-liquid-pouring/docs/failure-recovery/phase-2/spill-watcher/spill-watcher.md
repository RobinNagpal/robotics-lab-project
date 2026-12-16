# Phase 2, Watcher 1: the Spill Watcher

v1 is a simulated lab task. Two robot arms pour "liquid" (small 7 mm balls) from one test tube into another. Balls
that miss the receiver fall into a **tray** on the table under the pouring point.

In [Phase 1](../../phase-1/phase-1.md) the spill watcher cheated: it asked the simulator how many balls lay
in the tray. A real robot can't do that. In Phase 2 a **camera looks at the tray**, and a vision model counts
the balls in it, live, all through the pour. The rest stays as in Phase 1: the boss and its rules do not change.

## Words used on this page

| Word | Meaning |
|---|---|
| **Source** | the tube poured **from**. Arm B holds it and tips it |
| **Receiver** | the tube poured **into**. Arm A holds it still |
| **Tray** | a shallow green tray on the table under the pouring point. Balls that miss land in it |
| **Check rack** | the red rack where a receiver with a problem goes, for a person to look at |
| **Spill** | balls in the tray. 2% of the tube or less (3 balls medium, 4 large) is **small**; more is **big** |
| **Tray camera** | the new camera for this watcher, zoomed in so it sees only the tray |

## Why the spill watcher

- A spill is the failure a person notices first, and a big one must stop the job.
- Every ball in the tray is one ball short in the receiver, so the count also explains a "too little" result.
- It is the simplest picture problem of the four Phase 2 watchers: small round balls on a plain green floor.

## What the watcher must do

Every 0.1 s during the pour it says **how many balls are in the tray**. The boss uses that number with the same
rules as Phase 1:

| What the watcher sees | What the boss does |
|---|---|
| the count goes up by 2 or more within 1 s (balls are missing the receiver now) | stop tipping, make it safe, line up again, carry on (R11) |
| the count stays at 2% of the tube or less | small spill: write it down, finish the pour (R21) |
| the count goes over 2% | big spill: stop, put the tubes back, receiver to the check rack, call a person (R22) |

One change from Phase 1: Phase 1 checked for a big spill only after the pour. Now the count is live, so the
boss stops **as soon as** it goes over 2%.

## Which camera, and where

The existing cameras can't do this job (measured with 8 balls in the tray and both tubes at the pouring point):

| Camera | Balls seen (of 8) | Why not |
|---|---|---|
| Pour camera | 0 | it looks level with the receiver; the tray is below its picture |
| Overhead camera | 4 | the two arms cover half the tray; a ball is about 3 x 3 pixels |
| Front camera | 6 to 7 | only for people watching; a real lab would not have it; a ball is about 2 x 2 pixels |
| Wrist cameras | 0 | they look along the fingers, not down at the tray |

So we add **one new camera, the tray camera**, fixed to the table, zoomed so the tray fills its picture.

### The camera check (16 Dec)

**How we chose the place.** We recorded 6 Phase 1 runs with spills (small spill, big spill, lip moves away, too
much; large and medium tubes), with the position of everything every 0.1 s. Then we tried 360 places for the
camera, all round the tray, at 5 heights and 3 distances. Each one was pointed at the tray and zoomed in until
the tray filled its picture. For each place we measured, during the 246 moments when the source was tipped
over the tray:

- how much of the tray floor the camera can see (the arms or tubes may be in the way);
- how many of the balls really lying in the tray it can see (356 balls over those moments);
- how close the arms come to the camera during the **whole** run, pick and put-back included. A place where an
  arm comes within 10 cm is not allowed. 91 of the 360 places passed this.

**Result:**

| Place | Tray floor seen (average / worst moment) | Balls in the tray seen | Closest arm |
|---|---|---|---|
| **Chosen:** front left corner, 87 cm high, looking down at 60 degrees | **97% / 96%** | **92%** | 29 cm |
| Back right corner, 87 cm high, 60 degrees | 94% / 85% | 89% | 22 cm |
| Straight above the tray, 1 m high | 40% / 31% | 33% | 20 cm |

Straight above is the worst place: both arms and the tubes are right over the tray during the pour. From a
corner, looking in at 60 degrees, the camera sees under the arms.

**The tray camera:**

- Place: x 0.10 m, y -0.35 m, 0.87 m above the table: over the front left corner, on Arm B's side, near the
  destination rack. It needs a pole or a bracket on the table's edge.
- Looks at the middle of the tray, 60 degrees down, 1 m away.
- Narrow lens (16 degrees), 640 x 480 pictures: 0.6 mm per pixel, so **a ball is about 10 to 12 pixels across**
  (2 x 2 on the front camera).
- The camera and the tray never move, so the tray is always in the same place in the picture. The watcher
  only looks inside the tray's outline.

| A big spill (14 balls in the tray) | A small spill (1 ball) |
|---|---|
| ![big spill](images/tray-camera-big-spill.png) | ![small spill](images/tray-camera-small-spill.png) |

**What it can't see (8% of the balls):** most likely balls hidden behind the spare tubes standing in the empty rack in
front of the tray, and balls lying on top of or behind other balls in a big pile. For the rules this matters
little: the big-spill limit is 3 or 4 balls, and a big spill has many more.

The pictures are from the simulation's own renderer. The pour itself is above the top of the picture.

## If we want no model: a scale under the tray

The simplest and most exact way is no camera at all: stand the tray on a **weighing scale**. Each ball adds the
same weight, so the scale gives the count directly, with no training. In a real lab this is probably what you
would do. We use a camera here to learn how a vision watcher is built, and keep the scale as the fallback.

## The plan

| # | Step | Status |
|---|---|---|
| 1 | Camera check: where the tray camera goes | **done**: front left corner, 60 degrees down, 97% of the tray seen |
| 2 | Dataset: pours with small and big spills and none; tray pictures with the true count | not started |
| 3 | Simple rule: compare with the empty-tray picture and count the new spots | not started |
| 4 | Model: small custom network or YOLO, chosen after step 2 | not started |
| 5 | In the loop: replace the simulator's count; run Phase 1's spill cases and normal pours | not started |

## Results

Not yet.
