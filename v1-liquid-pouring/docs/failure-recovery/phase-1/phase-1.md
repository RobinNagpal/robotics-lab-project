# v1 Failure Recovery: Phase 1

v1 is a simulated lab task. Two robot arms pour "liquid" (small balls) from one test tube into another until the
second tube is 50% full, then put both tubes back in racks. Phase 1 makes the 8 failures of the
[plan](../plan.md) happen on purpose in the middle of a pour, notices each one, and fixes it, all in the
simulation. **No model is trained in Phase 1**: the watchers read the simulator's own numbers, and the decisions
come from a fixed rule book.

The code is in `v1-liquid-pouring/step-4-failure-recovery/`. What Phase 1 adds to prevention (the tray, the 80%
maximum, never pouring blind) is in [failure prevention](../../failure-prevention/failure-prevention.md), Part 3.

## Words used on this page

| Word | Meaning |
|---|---|
| **Source** | the tube poured **from**. Arm B holds it and tips it |
| **Receiver** | the tube poured **into**, empty at the start. Arm A holds it still |
| **Lip** | the point on the source's rim where the balls leave |
| **Level** | how full the receiver is, as a % of its height |
| **Window** | 48 to 52%: the level counts as right inside it |
| **Scale** | the simulator's exact count of balls in the receiver, standing in for a perfect weighing scale. v1 has no real scale: Arm A holds the receiver in the air, so nothing could weigh it. A real lab would weigh the receiver instead |
| **Watcher** | a small check that runs all through the pour and reports one kind of problem |
| **Boss** | the program that hears the watchers and decides what to do, from its rule book |
| **Make it safe** | tip the source back to 70 degrees (no balls flow below about 81) and hold still |
| **Simulator's truth** | numbers only the simulator knows, such as the exact ball count. A real robot would not have them |

## How it works

1. **The pour starts** as in Step 2: Arm B tips the source, the level network reads the level from the pour
   camera, and Arm B tips back when the target is near.
2. **The failure maker** makes one failure happen at a set moment, usually when the receiver is 20 to 30% full.
3. **The watchers** look 10 times a second. When one sees a problem, the pour stops at once.
4. **The boss** makes it safe, measures again, finds the matching rule, and does what it says: carry on, fix
   (line up again, top up, pick again, pour off), mark the tube, or stop and call a person.
5. **At the end**, the receiver goes to the normal rack if it is right, or to the **check rack** if it has a
   problem. Every rule used is written to the run's log and shown under the video.

### New things on the table

| Object | Where | What it is for |
|---|---|---|
| **Tray** | under the pouring point | catches balls that miss the receiver, so they can be counted (stands in for a spill sensor) |
| **Waste beaker** | on Arm A's side | Arm A pours extra balls into it when the receiver has too many |
| **Check rack** | on Arm A's side, red | every receiver with a problem goes here, so a person can find it |

All three sit at fixed places. Step 0 does not look for them, so Step 0 did not change.

### The job sheet

What a person decides before the run. The boss never changes it; changing the sheet changes what the boss does.

| Setting | Value |
|---|---|
| Target | 50% (72% for the "too much, high target" case) |
| Allowed | 48 to 52% |
| Maximum fill | 80%: never pour past this |
| Hard maximum | 90%: over this the receiver is not moved; a person is called |
| Liquid | harmless: a small spill is written down, not a reason to stop |
| Pouring off | allowed |
| Small spill | up to 2% of the tube (3 balls medium, 4 large) |
| Tries of one fix | 2, then the tube is marked |
| Top-ups | up to 3 |

## The 8 failures

| # | Failure | How we make it | How it is noticed | What the boss does |
|---|---|---|---|---|
| 1 | **Too much** | the tip back starts 1.5 s late (3 s for the 72% target) | the scale (true count) after the pour | Arm A pours the extra into the waste beaker. Can't: mark "too much" |
| 2 | **Too little** | the source is left with only 85% of the balls the target needs | tilted all the way, nothing comes out for 3 s | top up; source empty: mark "too little" |
| 3 | **Small spill** | the lip pushed 2.5 mm to the side for 3 s | balls in the tray, counted at the check after the pour (2 or more within 1 s stop the pour and line up again) | 2% of the tube or less: write it down, carry on |
| 3 | **Big spill** | Arm B tips suddenly (12 degrees a second for 0.8 s) | balls in the tray over 2% of the tube | stop, tubes back, receiver to the check rack, call a person |
| 4 | **Source turns in the fingers** | the source turned 15 degrees in Arm B's fingers | the tube's turn in the fingers (over 30 degrees from where Step 1b left it) | make it safe, measure the grip again, line up, top up |
| 4 | **Source slides in the fingers** | the source slid 6 mm along its length | the tube's slide in the fingers (over 8 mm), or the lip can't be lined up | put the source back in its cell and pick it again |
| 5 | **Lip moves away** | Arm A's hold jumps 6 mm sideways and stays | the lip more than 3.5 mm from its planned place | make it safe, line up again, top up |
| 6 | **Camera dead** | the pour camera sends black pictures for 6 s | the picture is all dark | make it safe, wait 3 s; still dead: finish slowly with the scale alone |
| 6 | **Camera wrong** | the level network reads 10 points too low from then on | camera and scale more than 8 points apart (5 when still) | read both again when still; still apart: mark "amount unknown" |
| 7 | **Arm B stops** | Arm B (the arm tipping the source) held still for 3 s mid-pour, still tipped, as a safety stop would; Arm A keeps holding the receiver | the boss knows the arm was stopped | hold; when released, make it safe, measure, top up |
| 8 | **Source falls** | Arm B's fingers open | Arm B's fingers opened over 10 mm, or 30 mm from where they held the tube | stop everything, Arm B up and away, call a person |

The watchers' limits were set clearly above the largest values of 5 normal pours (nothing made to fail): the
tube turned up to 20 degrees and slid up to 6.2 mm in the fingers (large tubes move as they tip), the lip
stayed within 1.3 mm, and the camera stayed within 3.9 points of the scale.

## The rule book

The boss has 24 fixed rules (`recovery/boss.py`). The rule numbers are shown under each video.

| Rule | When | Message | What the boss does |
|---|---|---|---|
| R1 | any | Arm B stopped by the safety stop | hold; when released: make it safe, measure, go on |
| R2 | any | a tube is no longer in its arm's fingers | stop everything: Arm B up and away, call a person |
| R3 | pouring | the pour camera sends no picture | make it safe; wait up to 3 s for the camera |
| R4 | waiting | the camera is back | read the level when still; agrees with the scale: go on |
| R5 | waiting | the camera is still dead after 3 s | finish slowly with the scale alone |
| R6 | pouring | the camera and the scale disagree | make it safe, read both again when still |
| R7 | checking | they still disagree when still | amount unknown: mark it, receiver to the check rack |
| R8 | pouring | the source turned or slid in the fingers | make it safe, measure the grip again, line up, go on |
| R9 | pouring | it turned or slid again, slid far, or would now touch Arm A when tipped | put the source back in its cell and pick it again |
| R10 | pouring | the lip is off the opening | make it safe, line up again, go on |
| R11 | pouring | balls are landing outside the receiver | make it safe, line up again, go on |
| R12 | pouring | the receiver reached the maximum fill | make it safe at once, then check |
| R13 | pouring | tilted all the way and nothing comes out | the source is empty: stop pouring, then check |
| R14 | any | the same fix failed too often | mark it: receiver to the check rack |
| R15 | checking | the level is inside the allowed range | carry on: receiver to the destination rack |
| R16 | checking | too little, and the source still has balls | top up |
| R17 | checking | too little, the source is empty or the top-ups are used up | mark it 'too little' |
| R18 | checking | too much, pouring off is allowed | Arm A pours the extra into the waste beaker |
| R19 | checking | too much, pouring off not allowed or did not work | mark it 'too much' |
| R20 | checking | over the hard maximum | do not move the receiver: hold it, call a person |
| R21 | checking | a small spill of a harmless liquid | write it down, carry on |
| R22 | checking | a big spill, or a harmful liquid | stop: tubes back, receiver to the check rack, call a person |
| R23 | any | an arm cannot reach where it must go | make it safe, mark it |
| R24 | any | anything not in this table | stop everything, call a person |

## Results

Each case was run once, with recovery on, on one scene: seed150 (large tubes), except "too much" and "arm
stops" on seed151 (medium tubes). Each run has a video, low quality, with the boss's decisions written under
the picture.

| # | Case | What the boss did | End | Video |
|---|---|---|---|---|
| 1 | Too much | poured 10 balls off into the waste beaker | 49.5%, fixed | [1-too-much](videos/1-too-much.mp4) |
| 1 | Too much, high target (large) | pour-off stopped: the large tube turns in Arm A's fingers | marked "too much", check rack | [1-too-much-high](videos/1-too-much-high.mp4) |
| 2 | Too little | topped up, source ran empty | marked "too little", check rack | [2-too-little](videos/2-too-little.mp4) |
| 3 | Small spill | wrote it down, carried on | 51%, pass | [3-spill-small](videos/3-spill-small.mp4) |
| 3 | Big spill | stopped, called a person | stopped, check rack | [3-spill-big](videos/3-spill-big.mp4) |
| 4 | Turn in fingers | measured the grip again, lined up, topped up | 50.5%, fixed | [4-turn](videos/4-turn.mp4) |
| 4 | Slide in fingers | put the source back, picked it again | 50.0%, fixed | [4-slide](videos/4-slide.mp4) |
| 5 | Lip moves away | lined up again, topped up; 1 ball spilled, written down | 50.0%, fixed | [5-lip-away](videos/5-lip-away.mp4) |
| 6 | Camera dead | waited 3 s, finished slowly with the scale | 50.0% | [6-camera-dead](videos/6-camera-dead.mp4) |
| 6 | Camera wrong | camera and scale disagreed when still | marked "amount unknown", check rack | [6-camera-wrong](videos/6-camera-wrong.mp4) |
| 7 | Arm B stops | held, then made safe and went on | 49.5% | [7-arm-stop](videos/7-arm-stop.mp4) |
| 8 | Source falls | noticed at once, stopped everything | stopped | [8-drop](videos/8-drop.mp4) |

Every case ended with the right kind of decision: fixed when it could be fixed, marked when it could not, and
stopped when it was not safe to go on.

## Left out for now

- **No full test over all scenes.** Each case was run on one scene only. A full test (6 scenes, recovery on and
  off, 144 runs, about 2 hours) was not run. A first try was not trusted: it reused worker processes, and some
  runs got wrong camera readings. The code now starts a fresh process for every run.
- **Picking again fails on 2 scenes** (seed152 too little, seed156 slide): Arm B can't take the source out of the
  pour without touching something. It stops safely, still holding the tube.
- **Lip moves away on seed152:** the pour ends right (50%), but when Arm B lifts the source to put it back, the
  simulation blows up and both tubes are thrown. It happens only after "line up again".
- **Pouring off large tubes** doesn't work in the v1 scene: v1's finger pads have no grip against turning (v3
  added it). The tube turns in Arm A's fingers, the pour-off stops safely, and the tube is marked "too much".
- **Old problems, not from this work** (already in Steps 1b to 3): seed151 puts the source in cell 6, not its
  own cell; Step 3 sometimes finds no way to set the source down (seen after the camera-dead run); Arm A's
  grip slowly slips.

## After Phase 1: Phase 2

Phase 2 replaced the simulator's truth with watchers a real robot could have, one at a time, each in the live
pour:

- **Spills:** a new tray camera and a small network that counts the balls in the tray
  ([spill-watcher.md](../phase-2/spill-watcher/spill-watcher.md)).
- **The tube in the fingers:** the fingers opening 0.3 mm; no camera or model needed
  ([tube-in-fingers.md](../phase-2/tube-in-fingers/tube-in-fingers.md)).
- **The lip over the opening:** a new lip camera with the pour camera, and a small network
  ([lip-watcher.md](../phase-2/lip-watcher/lip-watcher.md)).

The 4th watcher, a "not normal" detector trained on good pours only, was dropped (18 Dec): every planned
failure already has its own watcher. Two simple checks replace it: the pick check (is the tube really in the
fingers after the pick: [pick-check.md](../phase-2/pick-check/pick-check.md)) and the put-back check (are the
tubes in the right cells at the end: [put-back-check.md](../phase-2/put-back-check/put-back-check.md)). One run
now does the whole job with all of them ([whole-job.md](../phase-2/whole-job/whole-job.md)). See
[where-we-are.md](../where-we-are.md).

## How to run

From `step-4-failure-recovery/`:

```bash
# one case on one scene, with a video
pixi run python -m recovery.run --cases 5-lip-away --starts seed150_size200 --modes on --film
# several cases and scenes, recovery on and off
pixi run python -m recovery.run --cases <case …> --starts <scene …> --modes on off --workers 4
```

Results go in `runs/` (not in git). The cases are listed in `recovery/faults.py` (`CASES`).
