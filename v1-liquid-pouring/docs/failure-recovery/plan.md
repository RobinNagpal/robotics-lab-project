# v1 Failure Recovery: the Plan

This is a plan. Nothing is built yet.

The general pouring plan is in
[failure recovery: pouring](../../../failure-recovery/pouring/failures.md). This page says how we add it to the v1
simulation: make the failures happen on purpose, notice them, and fix them.

## What v1 already has

| Part | Where | Useful for recovery as |
|---|---|---|
| Level network (custom CNN on the pour camera): the level, the flow, the balls in the air | Step 2 | **The amount watcher**, ready |
| Programmed pour with top-ups | Step 2 | The **top-up** fix is already there |
| Put back and the final check (level, balls lost, tubes in their cells) | Step 3 | **The check after the pour** |
| The coordinator that runs both arms | Step 1b, Step 3 | Becomes **the boss** |

## What v1 does not have yet

- A way to **make a failure happen** on purpose.
- **The boss's table** of decisions, and a **job sheet** for each pour.
- A **"make it safe"** move used after any failure.
- A **waste container**, to pour extra balls into.
- Models for the tube in the fingers and for the lip over the opening. The pour still uses the simulator's
  truth for these.

## How v1 is different from the general plan

- **The receiver is held in the air by Arm A.** There is no scale and no tray. The simulator's true ball count
  stands in for a perfect scale, and we always say so.
- **The liquid is 7 mm balls.** 2% of a tube is 3 balls (medium) or 4 balls (large), so a "1-2% spill" is 1 to 4
  balls.
- **No open tube stands near the pouring point.** Failure 9 (the right amount in the wrong place) cannot happen
  here, so it is left out.

## The 8 failures

| # | Failure | How we make it happen | How we notice it (phase 1) | Fix |
|---|---|---|---|---|
| 1 | **Too much** | A late or wrong reading: the stop is delayed, or the reading is set too low | Amount watcher | Pour the extra off into the waste container, or mark it |
| 2 | **Too little** | A source with too little in it, or the pour stopped early | Amount watcher | Top up. Source empty: mark it |
| 3 | **Small spill** | The lip pushed a few mm off the opening for a moment | Count of balls outside both tubes | Harmless and small: carry on and write it down. Big: stop |
| 4 | **Source turns or slides in the fingers** | The pad friction lowered for a moment, in the middle of the pour | Tube pose in Arm B's fingers | Make it safe, line up again, top up. Again: put the source back and pick it again |
| 5 | **Lip moves away from the opening** | The receiver jumps 5 mm in the middle of the pour | Gap between the lip and the rim | Make it safe, line up again, top up |
| 6 | **The camera fails** | The pour camera's picture freezes or goes black | "I am alive" check; camera and count disagree | Make it safe, wait, read again. Still failing: mark it |
| 7 | **Arm B stops in the middle of the pour** | Arm B frozen for 2 to 5 s while tilted (stands in for a safety stop) | The boss knows the arm was stopped | Tip back first, measure, then top up |
| 8 | **The source falls** | Arm B's fingers opened | Tube no longer in the fingers | Stop everything |

## The phases

### Phase 1: the failures and the boss, with the simulator's truth (no training)

- A **failure maker**: which failure, when, and how strong.
- **The boss**: a fixed table of rules, and a job sheet for each scene (target 50%, allowed 48 to 52%, maximum
  80%, the liquid is harmless, pouring off is allowed).
- **"Make it safe"**: tip back below the angle where balls start to flow, and hold still.
- **The fixes**, a log of each decision, and a new skill: **pour off** extra balls into a waste container.
- The watchers read the simulator's truth for now, as the pour did before the level network. The amount watcher
  uses the level network as the camera, and the true count as the scale, so the two can disagree.

The result is a **recovery test**: each failure on about 10 test scenes, without recovery and with it. Scored
by: was the decision right (carry on, mark, or stop), balls lost, and the final level.

### Phase 2: trained watchers instead of the truth, one at a time

Each one with a rule to compare against, on the same test scenes:

| Model | Replaces | Learns from | Rule to compare with |
|---|---|---|---|
| **Spill output** on the level network: "balls outside the receiver" | The true count of lost balls | The pours we have, plus phase 1's spill pours. The simulator gives the answers for free | Before and after picture compare |
| **Tube-in-fingers model** on the wrist camera: the tube's tilt and slide | The true tube pose (also helps the normal pour) | Wrist pictures from the pours | Edges found in the depth picture |
| **Lip-over-opening model** on the pour camera: the gap in mm | The true aim | Pour pictures, with phase 1's shifted pours | A fixed offset from the rim found in the picture |
| **"Not normal" detector** (autoencoder): level, flow, tilt, joint errors and tube pose over the last half second | Nothing: new. It catches failures nobody planned for | Good pours only. Then checked on all of phase 1's failures | A fixed limit on each signal |

### Phase 3, later: teach ACT to recover

Record the programmed pour recovering from the phase 1 failures, and train ACT on it. Only after the plain ACT
pour works better than it does now (1 of 6 whole runs).

## Where

A new folder, `v1-liquid-pouring/step-4-failure-recovery/`, that uses the code of Step 2 and Step 3, as Step 3
uses Step 2.

## Time on this Mac (4 workers)

- One recovery test (8 failures, about 10 scenes, about 40 s each): about 15 to 20 minutes.
- Pictures for a phase 2 model: about 30 to 45 minutes. Training: about 15 minutes.
