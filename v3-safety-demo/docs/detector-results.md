# The hand detector: results

27 November 2026. Approach and decisions: [detector.md](detector.md).

## Detector v1 in one line

**On 3,000 test pictures from jobs it never saw, the safety feature (YOLO11n v1 + depth + the fixed rule) missed
21 of 840 hands in the stop zone (2.5%, at most 3.6% at 95% confidence) and slowed or stopped the arm for nothing
on 42 of 1,572 clear pictures (2.7%).** Most misses are dark gloves partly hidden under the robot arm, which the
training pictures hardly had.

## Training

| | |
|---|---|
| Model | YOLO11n (Ultralytics 8.4), from its COCO weights, one class "hand" |
| Data | 1,200 training pictures (1,027 hand boxes), 300 validation |
| Settings | 640 pixels, batch 16, 20 epochs, up-down flips off, everything else Ultralytics' default |
| Time | 21.5 minutes on the Apple M5 GPU (18.6 pictures a second) |
| Validation, last epoch | precision 99.8%, recall 98.4%, mAP50 0.994, mAP50-95 0.907 |
| Confidence threshold | 0.2, chosen on validation (fewest missed hands with false alarms under 10%) |

## The test (3,000 pictures, seeds 4 to 7)

1,428 pictures have a person in a zone (840 in the stop zone, 588 in the warning zone); 1,572 are clear (459 with
nobody, the rest with a person outside the zones). Rates with their 95% upper bound (exact binomial).

| | Missed: hand in a zone, a safer zone chosen | Missed stop: hand in stop zone, arm not stopped | False alarm when clear |
|---|---|---|---|
| **v1: YOLO + depth + rule** | **28 of 1,428 (2.0%, ≤ 2.7%)** | **21 of 840 (2.5%, ≤ 3.6%)** | **42 of 1,572 (2.7%, ≤ 3.4%)** |
| Perfect boxes + depth + rule (the rule alone) | 10 of 1,428 (0.7%, ≤ 1.2%) | 3 of 840 (0.4%, ≤ 0.9%) | 42 of 1,572 (2.7%, ≤ 3.4%) |
| v1 YOLO, no depth (worst-case height rule) | 27 of 1,428 (1.9%, ≤ 2.6%) | 21 of 840 (2.5%, ≤ 3.6%) | 568 of 1,572 (36.1%, ≤ 38.2%) |

What the three rows say:

- **Depth is what makes the feature usable.** Without it, the arm would slow down for nothing on 36% of clear
  pictures; with it, 2.7%. Missed hands are about the same either way: they come from the detector, not the rule.
- **The rule alone misses 10**, all of them the known limitations ([detector.md](detector.md#known-limitations-found-while-building-keep-for-the-report)):
  3 hands hidden under the robot (1 to 4 pixels showing) and 7 pictures where only the person's arm, not the
  hand, is in the warning zone.
- **YOLO adds 18 misses**, all in the stop zone. The rule's 2.7% false alarms come from its 2 cm safety margin
  (hands hovering just outside the warning zone's edge); without the margin they were 0.2%, but 2 hands right on
  the edge were missed.

## Where v1 misses (per condition)

Hands in a zone, missed by v1 (all causes, including the 10 the rule alone misses):

| Condition | Missed |
|---|---|
| Hand partly hidden (fewer than 300 pixels show) | **14 of 30** |
| Hand fully visible | 11 of 1,395 (7 of them: only the arm in the zone) |
| Hand hidden (fewer than 12 pixels) | 3 of 3 |
| Black glove | **11 of 171** |
| Blue / green / purple glove | 6 of 152 / 4 of 191 / 4 of 177 |
| White glove; bare skin (4 tones) | 1 of 187; 2 of 550 |
| Small hand (size < 0.95) / medium / large (> 1.05) | 14 of 467 / 9 of 449 / 5 of 512 |
| Dim / normal / bright light | 8 of 372 / 11 of 716 / 9 of 340 |
| Hand low (< 20 cm) / middle / high (> 35 cm) | 10 of 415 / 18 of 971 / 0 of 42 |

Lighting barely matters. What matters is **how much of the hand shows** and **dark gloves**: the 18 hands YOLO
itself missed are all in the stop zone, next to or under the robot arm, most of them dark gloves against the
arm's dark links.

![The 18 hands YOLO v1 missed](figures/v1-missed-hands.jpg)

Green: the true hand box. Magenta: YOLO's boxes below the threshold, where there were any. 13 of the 18 are partly
hidden by the robot; 5 are fully visible (3 of them black gloves).

## What this means for v2

The training pictures had few hands near the robot: only 1% of them show a partly hidden hand. v2 should add
pictures of hands reaching in where the arm is working (so the arm partly covers them), with more dark gloves,
and be checked against the same frozen test set: released only if it is no worse than v1 on every condition
(plan.md, the update test).

Numbers: `results/evaluation_v1.json` (`python evaluate.py --weights runs/v1/weights/best.pt --name v1`).

## Detectors v2, v3 and v4 (the update test)

27 to 30 November 2026. Each new version must pass the update test against the version in use, on the same
3,000 frozen test pictures (`release_check.py`, rules fixed before each candidate was evaluated):

1. no more missed hands in the stop zone; 2. no more missed hands in any zone; 3. false alarms on clear pictures
at most 1 point higher; 4. under every condition (lighting, glove, sleeve, hand size, height, how much shows) at
most 1 more miss; 5. (added after v2's closed-loop failure) no more false alarms with nobody there, over every
other recorded moment of the 4 test jobs (2,570 pictures).

| Version | What changed | Threshold | Missed (in a zone) | Missed stop | False alarm when clear | Nobody there | Update test |
|---|---|---|---|---|---|---|---|
| v1 | first release, 1,200 pictures | 0.2 | 28 of 1,428 | 21 of 840 | 42 of 1,572 (2.7%) | 3 of 2,570 | (first) |
| v2 | +600 hands near the robot, dark gloves | 0.1 | 12 | 5 | 50 (3.2%) | 8 | passed rules 1-4 |
| v3, first try | +472 "no hand" pictures of the robot in awkward poses | 0.4 | 21 | 13 | 40 (2.5%) | 2 | **failed** (rule 4: partly hidden hands 4 → 12 of 30, low hands, all hand sizes) |
| v3, second try | same model, new tie-break (below) | 0.05 | 10 | 3 | 69 (4.4%) | 5 | **failed** (rule 3: +1.2 points) |
| **v4** | from v3: +600 more hands near the robot; threshold on 1,200 validation pictures | 0.05 | **10** | **2** | **45 (2.9%)** | **3** | **passed rules 1-5; released and active** |

**v4 in one line:** on the 3,000 test pictures, YOLO v4 + depth missed 10 of 1,428 hands in a zone, as few as
the rule alone with perfect boxes (10: the hands hidden under the robot and the arm-only reaches), and 2 of 840
in the stop zone (at most 0.7% at 95% confidence); with nobody there it raised 3 false alarms in 2,570 pictures,
against v2's 8 that stalled the closed-loop job. Against v2, it misses fewer black gloves (4 → 2), low hands
(3 → 2) and small hands (6 → 5); partly hidden hands stay at 4 of 30.

Training v4: from v3's weights, 2,872 pictures (train 1,200, train_extra 600, train_extra2 600, train_negatives
472), 10 epochs, 19.9 minutes on the M5 GPU. v3: from v2's, 2,272 pictures, 10 epochs, 22.4 minutes.

### Deviation from the plan: how the threshold is chosen

The confidence threshold is chosen on validation pictures, never on test pictures. v3 showed two flaws in how:

- **Too few validation pictures.** With 300, v3 missed the same one hand at every threshold from 0.05 to 0.4,
  with the same false alarms. The rule broke the tie by taking the **highest**, 0.4, just before the cliff
  (0.5 missed 4), and on the test v3 missed 13 stop-zone hands. For a safety function that tie-break leans the
  wrong way.
- **A cap that didn't match the release rule.** Validation false alarms were capped at 10%, while rule 3 allows
  only 1 point more than the version in use. Taking the lowest threshold instead then failed rule 3.

Changed on 30 November, before v3's second evaluation (the tie-break) and before v4 was trained (the rest): ties
go to the **lowest** threshold; validation is **1,200 pictures** (`val` + the new `val_extra`, from the
training jobs); with `--current`, false alarms on clear validation pictures must stay within **half of rule 3's
slack** above the current version's published test rate (for v4: 3.18% + 0.5 = 3.68%). The candidate's own test
pictures play no part. There was no git commit at that point, so the procedure's files were fingerprinted with
a timestamp before v4 was trained: `results/v4_procedure.json`.

Both failed v3 results are kept: `results/evaluation_v3_first.json`, `results/release_v3_first.json` (0.4) and
`results/evaluation_v3.json`, `results/release_v3.json` (0.05). Even on 1,200 validation pictures, v4 missed the
same 8 hands at every threshold from 0.05 to 0.3: a larger validation set of hard cases is a known gap for the
report.

## Detector v5: the gripper false alarm (1 December 2026)

**Why:** with v4 in the closed loop and nobody there, 5 of 20 jobs failed because v4 took the robot's gripper
holding a tube for a hand (docs/where-we-are.md, 30 November).

**What was done:** v3's jobs 0 to 7 were recorded again after v3's rack fix (the old recordings are kept in
`data/jobs_oldracks/`). v4 looked at every moment of the 4 training jobs, two lighting levels each (10,336
pictures, nobody there) and saw even a weak "hand" (score 0.01 or more) in only **39**, every one the gripper
holding a tube. Those 39 were repeated 5 times (`train_negatives2x5`, 195 pictures: no new rendering) and v5
was trained from v4's weights on v4's pictures plus these: 3,067 pictures, 10 epochs, 19.9 minutes on the M5
GPU. The threshold was chosen on the 1,200 validation pictures by the procedure above: **0.1** (0.05 would
have put false alarms on clear validation pictures above the cap, 3.36%).

**The update test** (`results/release_v5.json`; rule 5 on the recorded test jobs after the rack fix, 2,671
pictures, with v4 rerun on them: `results/nobody_test_v4_newracks.json`):

| Version | Threshold | Missed (in a zone) | Missed stop | False alarm when clear | Nobody there | Update test |
|---|---|---|---|---|---|---|
| v4 | 0.05 | 10 of 1,428 | 2 of 840 | 45 (2.86%) | 1 of 2,671 | (in use) |
| **v5** | 0.1 | **10** | **3** | **45 (2.86%)** | **0** (no box at all) | rules 2-5 passed; **rule 1 failed (2 → 3)** |

### Deviation: v5 released although it failed rule 1 by one picture

The one extra miss is `test_02467`: a hand in the stop zone with **1 pixel** showing, hidden under the robot.
It has no true box, so the rule with perfect boxes misses it too (the perfect-box misses are test_02467,
test_02490 and test_02874). v4 "found" it only by drawing a box (score 0.13) on the robot's own body where the
hand was hidden: the same habit, boxes on the robot, that stopped the closed-loop jobs. v5 no longer does that
(score 0.05 there, below its threshold). The other two stop-zone misses are the same pictures for both
versions (test_00598, test_02377).

Decision (1 December, the project owner asked for a decision between v4 and v5, accepting 2 or 3 failing
cases): **release v5**, because it removes the false alarms that cost 5 of 20 jobs, and its one extra miss is a
hand the camera cannot see, which no detector can be asked to find. The hidden-hand gap belongs to the camera
placement (see the open question on a second camera), not to the model. Rule 1 itself is not changed. The
closed-loop runs with a person reaching in are the check that this costs no safety.

Numbers: `results/evaluation_v*.json`, `results/nobody_test_v*.json`, `results/release_v*.json`.
