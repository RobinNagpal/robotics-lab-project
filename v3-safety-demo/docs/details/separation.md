# Speed and separation monitoring: how far the hand must stay from the robot

30 November 2026. Code: `ssm.py` (the distances), `guard.py` (the controlled stop, the reduced-speed check),
`sensing.py` (both detectors with the new rule). Tests: `tests/test_ssm.py`.

## Why the fixed zones were replaced

Until 30 November the safety feature used two fixed circles around the arm's base: a hand closer than 0.85 m
(the arm's reach) held the arm, a hand closer than 1.15 m slowed it. Those circles were not sized from how long
the system takes to stop. From a hand entering the stop zone to the arm standing still took up to 0.2 s, and a
hand at 2 m/s covers 40 cm in that time. A notified body would ask for the distance to be worked out, not
chosen.

Real collaborative robot cells use **speed and separation monitoring** (ISO/TS 15066, section 5.5.4): the robot
slows or stops by **the gap between the person and the robot as it is now**, and that gap must never be smaller
than the distance the robot needs to stop before the person can reach it. The depth camera already measures
where the hand is in 3D, so the gap can be measured directly.

The ML's job does not change: **YOLO finds the hand in the picture.** Everything after that is fixed, ordinary
code: the depth picture places the hand in space, the robot's outline comes from its joint readings, and the
decision comes from the distance formula below.

## The formula, with our numbers

The **protective separation distance** S (ISO/TS 15066):

    S = v_h (T_r + T_s)  +  v_r T_r  +  v_r T_s  +  C + Z_d + Z_r

| Term | Meaning | Value | Where it comes from |
|---|---|---|---|
| v_h | how fast a hand can approach | 2.0 m/s | ISO 13855's figure for a hand or arm reaching in; the simulated person reaches at 0.3 to 2.0 m/s |
| T_r | reaction time: hand there → arm told to stop | 0.2 s | one camera frame (0.1 s, the hand arrives just after a frame) + 0.1 s from frame to decision |
| T_s | stopping time once told | 0.35 s (full speed), 0.125 s (reduced) | the controlled stop's ramp (0.3 s or 0.075 s) + 0.05 s settling; measured below |
| v_r | the robot's fastest point | 1.375 m/s (full), 0.34 m/s (reduced) | the normal layer's measured-speed limits: it stops the arm if they are broken, so the ML can't make the robot faster |
| v_r T_s | distance the robot covers while stopping | | no credit taken for braking (the arm lags its targets) |
| C | the part of the hand the camera can't see | 3 cm | the camera sees the hand's top; its underside is about 3 cm lower |
| Z_d | depth camera error | 2 cm | as the fixed rule's depth margin |
| Z_r | robot position error | 1 cm | joint readings and the outline |

That gives three distances, measured from the robot's outline:

| | Distance | What happens |
|---|---|---|
| Stop, the arm at full speed | **1.92 m** | hand closer → controlled stop |
| Stop, the arm at reduced speed (25%) | **0.82 m** | hand closer → controlled stop |
| Warning | **2.12 m** (1.92 m + one frame of hand travel, 0.2 m) | hand closer → slow to 25% |

The warning band is one frame of hand travel wider than the full-speed stop distance, so a hand can't get from
outside the warning distance to inside the stop distance between two frames, and the arm is never let back up
to full speed with a hand that close.

**What this means in practice:** whenever someone stands at the bench, the arm works at reduced speed, and it
stops when a hand comes within about 80 cm of any part of it. That is how real collaborative cells behave; the
cost is time, which the runs measure.

The biggest term is v_h × (T_r + T_s): 1.1 m at full speed. A faster camera and detector (30 frames a second,
50 ms from frame to decision) would cut T_r from 0.2 to 0.08 s and the reduced-speed stop distance from 0.82 to
about 0.55 m. The settings are in one place (`ssm.settings()`, logged with every run).

## The robot's outline

Capsules 8 cm thick along the arm's joints, from its base to the point between the fingers, plus a sphere of
13 cm around that point for whatever the gripper holds.

- Every shape of the arm and gripper (visual ones too) stays inside it in 50 random arm poses (a test). Over
  recorded jobs, no real shape sits more than 7.6 cm from the joint line.
- Over recorded jobs, a held tube reaches at most 12.3 cm from the point between the fingers.

The outline comes from the arm's joint readings, which a robot controller has; no ML is involved.

## Two speeds, and which one counts

The guard stamps every camera frame with the robot's outline and its **speed setting** at that moment: "full"
or "reduced". The arm counts as "reduced" only once it has been slowing for **0.4 s** (its ramp-down,
measured up to 0.31 s); while it is still braking, the full-speed distance applies.

The **normal layer** (no ML) now also checks the reduced speed: once the ramp-down is over, a gripper faster than
0.34 m/s at reduced speed stops the arm. The first run found the ramp-down needed (see below).

## The controlled stop

Until 30 November a hold set the arm's targets to where it stood, which stopped it in 10 to 40 ms, braking at up
to 15 m/s² (1.5 g). No real arm stops like that, and on one test job it spilled an open tube and knocked it off
its seat in the rotor.

Now a hold is a **controlled stop along the path** (IEC 60204-1 stop category 2): the speed along v3's path eases
to zero at a fixed rate (0.3 s from full speed, 0.075 s from reduced speed), braking at about 3 m/s² at most,
then the arm is held where it stands. It speeds up again at the same rate, eases back onto v3's path (a few
millimetres away) and v3's script carries on where it paused. The normal layer's stop and the emergency stop are
still immediate.

Measured (the base joint swinging at 1.25 rad/s, the gripper at 0.64 m/s; `tests/test_ssm.py` checks both):

| | Time to stand still | Distance travelled | Allowed for in S |
|---|---|---|---|
| From full speed | 0.319 s | 15.9 cm | 0.35 s; 0.64 × 0.35 = 22 cm |
| From reduced speed | 0.096 s | 1.3 cm | 0.125 s |

## Results

The 4 test jobs (seeds 4 to 7, v3's whole job), a person reaching in every 6 to 20 s, the **perfect detector**
(the person's true position: this tests the rule and the stop, not the ML). `python compare_runs.py
person_perfect person_perfect_ssm_hardstop person_perfect_ssm`:

| | Fixed zones (27 Nov) | New rule, hard stop | **New rule, controlled stop** |
|---|---|---|---|
| Jobs loaded and balanced | 4 of 4 | 3 of 4 (seed 6 spilled) | **4 of 4** |
| Reaches (that came within the stop distance) | 93 (40) | 101 (75) | 104 (104) |
| Reaches touching the robot while it moved | 0 | 0 | **0** |
| Closest gap while the robot moved | 13 cm | 19 cm | **23 cm** |
| Longest stop (told → standing still) | 0.029 s | 0.037 s | 0.33 s (allowed 0.35) |
| Longest hand-crossing-the-stop-distance → standing still | 0.20 s | 0.23 s | 0.52 s (allowed T_r + T_s = 0.55) |
| Time held / slowed, 4 jobs | 121 s / 97 s | 236 s / 90 s | 305 s / 111 s |
| Normal-layer stops; logs verify; decisions replay | 0; yes; yes | 0; yes; yes | 0; yes; yes |

What it shows:

- **The rule holds:** no contact while moving, and every stop finished within the time the distances assume.
  The gap while moving is never zero by design: the distances make sure the robot has stopped before the hand
  can arrive, not that the hand stays far away.
- **The price is availability:** the arm was held 2.5 times as long as with the fixed zones (305 s against
  121 s over about 22 minutes of jobs). Every reach now comes within the stop distance of some part of the
  arm, because 0.82 m from the robot's outline covers most of the bench.
- "Closest to the robot's outline" goes slightly negative (−8.5 cm) because the person's hand reached into the
  outline while the robot stood held; contacts with a held robot are allowed (ISO/TS 15066: the separation
  only has to hold while the robot moves).

## Found while building it

1. **The reduced speed needs a ramp-down.** The first run (`results/person_perfect_ssm_first/`) stopped one job:
   the arm, told to slow from 0.75 m/s, was still at 0.55 m/s 0.1 s later and the new reduced-speed check tripped.
   It also meant the smaller reduced-speed distance had been applied while the arm was still braking. Fixed by
   the measured ramp-down above.
2. **The hard stop spilled a tube.** The second run (`results/person_perfect_ssm_hardstop/`): no contact on 101
   reaches, but seed 6 failed. Held twice at 0.5 m/s with an open tube, the tube spilled and did not seat in the
   rotor; the robot's own report said "NOT done". Fixed by the controlled stop.

## The floor scanner: someone walking up to the bench

**The problem the YOLO run found** (`results/person_yolo_v4/`, no scanner): one touch while the robot moved, on
seed 6. Not a detector miss: the simulated person's hand appeared at the bench's edge and reached straight in
at 1.98 m/s while the robot ran at full speed. At full speed the stop distance is 1.92 m, larger than the
distance from the bench's edge to the robot, so **on every reach (104 of 104 with the perfect detector) the hand
was already inside the stop distance when it appeared.** No camera over the bench alone can protect against
someone who appears and reaches in at once.

**The industry's answer** is a conventional presence sensor in front of the bench, most often a safety laser
scanner a little above the floor (IEC 61496-3; SICK nanoScan3, Pilz PSENscan and similar), or a safety mat. It
sees legs, any legs, and switches the robot to reduced speed before the person can reach the bench. No ML; no
new camera.

**In the simulation** (`sensing.FloorScanner`, `run_guarded.py --scanner`, on by default):

- the person walks up before each reach: through a 1 m strip in front of the bench at 1.6 m/s (ISO 13855's
  walking speed), so 0.625 s pass between stepping in and the hand starting; they walk out the same way;
- the scanner reports "someone at the bench" 0.1 s after they step in (and after they step out);
- the guard keeps the arm at reduced speed at most while it is on (logged; `replay` rebuilds it);
- 0.1 s + the 0.4 s ramp-down = 0.5 s < 0.625 s: the arm counts as at reduced speed before the hand can start,
  so the 0.82 m distance applies, not 1.92 m (`tests/test_ssm.py` checks it).

**Results**, test jobs 4 to 7, before the racks were fixed to the table on 1 Dec (`python compare_runs.py
person_perfect_ssm person_perfect_scanner_oldracks person_yolo_v4 person_yolo_v4_scanner_oldracks`):

| | Perfect, no scanner | Perfect + scanner | YOLO v4, no scanner | **YOLO v4 + scanner** |
|---|---|---|---|---|
| Reaches | 104 | 79 | 141 | 78 |
| Touching the robot while it moved | 0 | 0 | **1** | **0** |
| Hand already inside the stop distance when it appeared | 104 | 17 | 105 | 16 |
| Closest gap while the robot moved | 23 cm | 32 cm | −1.7 cm | 18 cm |
| Longest hand-inside → standing still | 0.52 s | 0.28 s | 0.51 s | 0.26 s |
| Held / slowed (4 jobs) | 305 s / 111 s | 224 s / 154 s | 837 s / 128 s | 223 s / 157 s |
| Jobs loaded and balanced | 4 of 4 | 3 of 4 | 3 of 4 | 3 of 4 |

- **No touch with the scanner**, with the perfect detector or YOLO. Stops now mostly start at reduced speed
  (about 0.1 s to stand still instead of 0.33 s), and the arm waits less: held 223 s against 837 s.
- **Seed 7 failed in v3's Step 3** ("no tube stands at [0.23 0.45]") in both scanner runs, the same way with the
  perfect detector and YOLO: not the safety feature. It is the kind of failure v3's rack fix of 30 November
  (racks fixed to the table; MuJoCo's sleeping woke a whole rack) removes; slowing the arm changes the timing
  that set it off. To rerun once that fix is merged.
- **Still open:** 16 of 78 reaches had the hand inside even the reduced-speed distance when it appeared (the
  robot working near the bench's edge, where the camera first sees the hand). None touched, but the camera's
  view should reach 0.82 m beyond everywhere the robot can be; a wider view or a second camera would close it.
  The reaches are fewer with the scanner (78 against 141) because seed 7 ended early.
