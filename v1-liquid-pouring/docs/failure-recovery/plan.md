# v1 Failure Recovery: the Plan

This is the plan as it was decided, with short notes on what was built. The code is in
`step-4-failure-recovery/`.

**Status (18 Dec, work wrapped up):** Phase 1 is done ([phase-1.md](phase-1/phase-1.md)). Phase 2 is done:
three watchers in the live pour. The 4th watcher ("not normal") was dropped: every planned failure already has
its own watcher. Two simple checks replace it: the **pick check** (is the tube really in the fingers after the
pick) and the **put-back check** (are the tubes in the right cells at the end). One run now does **the whole
job** with every model and check in it ([whole-job.md](phase-2/whole-job/whole-job.md)). Left for later: the
full tests over all scenes (not run, decided 18 Dec) and Phase 3. Where everything stands:
[where-we-are.md](where-we-are.md).

## The whole job at a glance

What happens in one job, from start to end: each step, what is used in it (a **trained model**, or a
**program** / **rule** written by hand), and what is checked after it, with what happens next.

```mermaid
flowchart TD
    START(["Start: tubes standing in their racks"])

    S0["<b>Step 0 · Find the racks and tubes</b><br/>Overhead camera<br/><i>Trained model:</i> Step 0 detector (YOLO)"]
    S1["<b>Step 1 · Pick and carry both tubes</b><br/>Wrist camera<br/><i>Trained model:</i> grasp network chooses where to hold<br/><i>Program:</i> the arm moves"]

    C1{{"<b>Pick check</b><br/>Is the tube really in the fingers?<br/><i>Rule:</i> the finger opening"}}
    STOP1(["Stop · call a person"])

    S2["<b>Step 2 · Pour to 50%</b><br/><i>Program:</i> Arm B tips the tube<br/><i>Trained model:</i> the level network says when to stop"]

    subgraph W ["Watchers: look at the pour 10 times a second"]
        W1["<b>Amount</b><br/>pour camera<br/><i>trained model</i> (the level network)"]
        W2["<b>Spill</b><br/>tray camera<br/><i>trained model</i>"]
        W3["<b>Lip over the opening</b><br/>pour + lip cameras<br/><i>trained model</i>"]
        W4["<b>Tube moving in the fingers</b><br/>finger opening<br/><i>rule</i>"]
        W5["<b>Camera alive · arm stopped</b><br/><i>rule</i>"]
    end

    BOSS{{"<b>The boss</b><br/>reads every watcher and decides<br/><i>Program:</i> a fixed rule book"}}

    FIX["<b>Fix it and go on</b><br/>tip back, line up again,<br/>top up, or pour the extra<br/>into the waste beaker"]
    MARK["<b>Stop the pour</b><br/>the receiver will go to the<br/>check rack for a person"]
    STOP2(["Stop · call a person"])

    S3["<b>Step 3 · Put the tubes back</b><br/><i>Program:</i> source to its own cell,<br/>receiver to the destination rack<br/>(or to the check rack)"]

    C3{{"<b>Put-back check</b><br/>Is every tube where it should be?<br/>Overhead camera<br/><i>Trained model:</i> Step 0 detector, then a <i>rule</i>"}}
    STOP3(["Stop · call a person"])
    DONE(["Job done"])

    START --> S0 --> S1 --> C1
    C1 -->|"fingers stopped on the tube"| S2
    C1 -->|"fingers closed on nothing"| STOP1

    S2 --> W5 & W4 & W3 & W2 & W1
    W5 & W4 & W3 & W2 & W1 --> BOSS
    BOSS -->|"small problem"| FIX
    BOSS -->|"cannot be fixed safely"| MARK
    BOSS --->|"all fine"| S3
    BOSS -->|"dangerous: tube fell,<br/>far too full"| STOP2
    FIX -->|"pour again"| S2
    MARK --> S3

    S3 --> C3
    C3 -->|"every tube in its cell"| DONE
    C3 -->|"a tube in the wrong place,<br/>leaning, or missing"| STOP3

    classDef step fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px,color:#0f172a
    classDef check fill:#fef3c7,stroke:#b45309,stroke-width:2px,color:#0f172a
    classDef watch fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef good fill:#dcfce7,stroke:#15803d,stroke-width:2px,color:#0f172a
    classDef fix fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef bad fill:#fee2e2,stroke:#b91c1c,stroke-width:2px,color:#0f172a
    class S0,S1,S2,S3 step
    class C1,C3,BOSS check
    class W1,W2,W3,W4,W5 watch
    class START,DONE good
    class FIX,MARK fix
    class STOP1,STOP2,STOP3 bad
```

| Colour | Meaning |
|---|---|
| Blue | a step of the job |
| Yellow | a check, or the boss deciding |
| Grey | a watcher: something the robot looks at or feels during the pour |
| Orange | a fix, or stopping the pour and marking the receiver |
| Red | the job stops and a person is called |

A **trained model** has learned from examples (pictures); a **rule** or **program** is written by hand. The
exact limits behind each check are on the pages in `phase-2/`.

The general pouring plan is in
[failure recovery: pouring](../../../failure-recovery/pouring/failures.md). This page says how we add it to the v1
simulation: make the failures happen on purpose, notice them, and fix them. What v1 already does to stop failures
before they happen is in [failure prevention](../failure-prevention/failure-prevention.md).

## Prevention or recovery?

If the pour carries on as normal, it is prevention. If the robot must stop the pour, or decide what to do with a
wrong result, it is recovery. Phase 1 splits like this:

| Prevention ([failure prevention](../failure-prevention/failure-prevention.md), Part 3) | Recovery ([failure recovery: Phase 1](phase-1/phase-1.md)) |
|---|---|
| The tray under the pouring point | Making each of the 8 failures happen on purpose |
| The 80% maximum fill, checked all through every pour | The watchers that notice each failure |
| Never pour blind: no camera, so finish with the scale alone, slowly | The boss, its rule book and the job sheet |
| After a re-pick, the way in a few mm higher, clear of Arm A | Make it safe, line up again, grip again, pick again |
| | Pour extra balls off into the waste beaker |
| | The check rack for tubes with a problem; stop and call a person |

## What v1 already has

| Part | Where | Useful for recovery as |
|---|---|---|
| Level network (custom CNN on the pour camera): the level, the flow, the balls in the air | Step 2 | **The amount watcher**, ready |
| Programmed pour with top-ups | Step 2 | The **top-up** fix is already there |
| Put back and the final check (level, balls lost, tubes in their cells) | Step 3 | **The check after the pour** |
| The coordinator that runs both arms | Step 1b, Step 3 | Becomes **the boss** |

## What v1 did not have before this work

All built since, in Phase 1 and Phase 2:


- A way to **make a failure happen** on purpose.
- **The boss's table** of decisions, and a **job sheet** for each pour.
- A **"make it safe"** move used after any failure.
- A **tray**, a **waste beaker** and a **check rack** (see "Decided" below).
- A way to notice the tube in the fingers and the lip over the opening without the simulator's truth. Phase 2
  replaced both: the finger opening, and the lip cameras with a small network.
- Two checks of the whole job: the **pick check** (the finger opening) and the **put-back check** (the overhead
  camera and Step 0's detector).
- **One run of the whole job**, from finding the tubes to the put-back check.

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
| 1 | **Too much** | A late or wrong reading: the stop is delayed, or the reading is set too low | Amount watcher | Arm A pours the extra into the waste beaker. Over 90%: stop |
| 2 | **Too little** | A source with too little in it, or the pour stopped early | Amount watcher | Top up. Source empty: receiver to the check rack |
| 3 | **Small spill** | The lip pushed a few mm off the opening for a moment | Balls landing in the tray | Small: carry on and write it down. Big: stop |
| 4 | **Source turns or slides in the fingers** | The pad friction lowered for a moment, in the middle of the pour | Tube pose in Arm B's fingers, and the finger opening | Make it safe, line up again, top up. Again: put the source back and pick it again |
| 5 | **Lip moves away from the opening** | The receiver jumps 5 mm in the middle of the pour | Gap between the lip and the rim | Make it safe, line up again, top up |
| 6 | **The camera fails** | The pour camera's picture freezes or goes black | "I am alive" check; camera and count disagree | Make it safe, wait, read again. Still failing: mark it |
| 7 | **Arm B stops in the middle of the pour** | Arm B frozen for 2 to 5 s while tilted (stands in for a safety stop) | The boss knows the arm was stopped | Tip back first, measure, then top up |
| 8 | **The source falls** | Arm B's fingers opened | Tube no longer in the fingers | Stop everything |

## Decided (15 Dec)

- **Three new objects** on the table, each at a fixed, known place (not found by Step 0, so Step 0 does not
  change):
  - a **tray** under the pouring point: catches spilled balls, and counts them (stands in for a leak sensor);
  - a **waste beaker** on Arm A's side: Arm A pours extra balls into it (failure 1);
  - a **check rack** on Arm A's side: every tube with a problem goes there, so a person can find it.
- **Failure 1:** pouring off is allowed. The liquid is harmless. To test the 80% and 90% steps, a few scenes get a
  higher target (about 75%), on scenes whose source holds enough balls.
- **Failure 4:** after the second turn in the fingers, Arm B puts the source back in its cell and picks it again.
- **Failure 7:** only the stop that holds the arm in place. A power cut comes later.

## What is a fixed rule, and what is a model

| Part | Phase 1 | Phase 2 |
|---|---|---|
| Making the failures happen | Program | Program |
| **Noticing** them | Simulator values and fixed limits; the level network for the amount | Trained models (below) |
| **Deciding** what to do | The boss: a fixed table | The same fixed table, on purpose |
| **Fixing** | Programmed moves; picking again uses Step 1's grasp network | The same; later, ACT (phase 3) |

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

**What was done instead (16 Dec):** each case was run once, on one scene, with a video. The full test over
all scenes was left out for now; see [phase-1.md](phase-1/phase-1.md), "Left out for now".

### Phase 2: trained watchers instead of the truth, one at a time

Each one with a rule to compare against, on the same test scenes:

| Model | Replaces | Learns from | Rule to compare with |
|---|---|---|---|
| **Spill watcher** on a new **tray camera** (decided 16 Dec, not the pour camera): balls in the tray, live. See [spill-watcher.md](phase-2/spill-watcher/spill-watcher.md) | The true count of lost balls | New pours with and without spills. The simulator gives the answers for free | Compare with the empty-tray picture, count the new spots |
| **Tube in the fingers**: no camera and no model in the end (16 Dec): the fingers opening 0.3 mm. See [tube-in-fingers.md](phase-2/tube-in-fingers/tube-in-fingers.md) | The true tube pose | The robot's own values in normal pours | (it is the rule) |
| **Lip watcher** on the pour camera and a new **lip camera** across the table (decided 17 Dec): finds the lip and the opening's centre in both pictures, then the lip's place in mm along the pour, sideways and in height. See [lip-watcher.md](phase-2/lip-watcher/lip-watcher.md) | The true aim, also in lining up again | Pours with the lip moved off its place on purpose, filmed by both cameras | Template matching: a small picture of each point, searched for |
| ~~**"Not normal" detector** (autoencoder)~~ **dropped (18 Dec)**: level, flow, tilt, joint errors and tube pose over the last half second | Nothing: new. It catches failures nobody planned for | Good pours only. Then checked on all of phase 1's failures | A fixed limit on each signal |
| **Pick check** (instead, 18 Dec): is the tube really in the fingers after the pick? The finger opening alone. See [pick-check.md](phase-2/pick-check/pick-check.md) | Nothing: new | (no model) | (it is the rule) |
| **Put-back check** (instead, 18 Dec): are the tubes in the right cells at the end? One overhead picture, Step 0's detector, a rule. See [put-back-check.md](phase-2/put-back-check/put-back-check.md) | The simulator's "is it in its cell" | (no new model: Step 0's) | (it is the rule) |

**Status (18 Dec):** the three watchers are built and in the live pour (`--watchers phase2`), each with a
small live test. The "not normal" detector was dropped: every planned failure already has its own watcher, and
it could only be tested on those. Two simple checks of the whole job replace it: the **put-back check**
([put-back-check.md](phase-2/put-back-check/put-back-check.md)), in the live run, and the **pick check**
([pick-check.md](phase-2/pick-check/pick-check.md)), in Step 1b's pick and in picking again. Since 18 Dec one run
does the whole job, the pick included ([whole-job.md](phase-2/whole-job/whole-job.md)). The noticing no longer asks the
simulator, except the scale (the true ball count, as in Phase 1: v1 has nowhere to put a real scale) and the
receiver's place when the tube first moves in.

### Phase 3, later: teach ACT to recover

Record the programmed pour recovering from the phase 1 failures, and train ACT on it. Only after the plain ACT
pour works better than it does now (1 of 6 whole runs).

## Where

A new folder, `v1-liquid-pouring/step-4-failure-recovery/`, that uses the code of Step 2 and Step 3, as Step 3
uses Step 2.

## Time on this Mac (4 workers)

- One recovery test (8 failures, about 10 scenes, about 40 s each): about 15 to 20 minutes.
- Pictures for a phase 2 model: about 30 to 45 minutes. Training: about 15 minutes.
