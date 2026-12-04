# Step 5 Approach: Close the Lid and Report

**Status: built as a report only; the lid is left open.** Decided 2026-11-23: as the centrifuge stands, the
arm cannot reach to push the lid shut ([lid-reach.md](lid-reach.md)). How well it works:
[results.md](results.md). The overview is in [steps.md](../../docs/solutions/steps.md#step-5-close-the-lid-and-report).

## Goal

A report a person can trust, for example "Balanced: 0.33 g out (limit 1.0 g), 4 tubes in holes 0, 1, 3, 4;
lid left open".

## Reporting (`report.py`)

1. **Camera check** (`camera_check`): from the rotor camera's depth picture, find the top of whatever stands
   on each hole's axis, and compare it with where a fully-in tube's top would be. Within 3 mm (`SEEN_MM`):
   seen seated. Higher: stuck short of the bottom. Nothing there: missing. A tube not seen seated is left out
   of the number and named in the report.
2. **The robot's own number** (`robot_report`): the imbalance worked out from the weights it read itself
   (Steps 1 and 3) and the holes it used. This is what a real robot could report.
3. **The examiner's number:** the same from the simulator's true weights and where the tubes really are
   (`grading.grade`), for grading only. The two should agree within a few hundredths of a gram.

## Closing the lid (studied, not used)

`close.py` plans the push: the closed fingers on the lid's inside face, pushing it round its hinge until the
latch catches, the wrist force sensor stopping the push if it rises too far. In the simulation a 20 N push
shuts and latches the lid in about 1.3 s. But from where the centrifuge stands the arm cannot reach the lid;
`lid_reach.py` uses `close.py` to test other layouts. The one that works (centrifuge turned +90°, 8 cm closer,
a stop holding the open lid at 85°) would mean rerunning Steps 1, 3 and 4. Options: [lid-reach.md](lid-reach.md#options).

## Planned at first, not built

- **A last look by Gemini Robotics-ER 2** at the rotor and front pictures ("is every hole loaded, and is the
  lid shut?"): not built, the Gemini quota ran out. The camera check above does the seated part.

## How it is measured (`results.md`)

The robot's number against the examiner's, and the same verdict (balanced or not); the camera check on tubes
placed by hand (seated, held 4, 8 and 12 mm high, missing).
