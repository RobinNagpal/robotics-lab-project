# Step 6 Approach: The Whole Run

**Status: built and measured as a fixed-order programmed run** (`run.py`). 30 Nov: 19 of 20 rotors balanced
([results.md](results.md)). The overview is in [steps.md](../../docs/solutions/steps.md#step-6-the-whole-run).

## Goal

The whole job with no help: find, weigh, plan, fill, load and report, each step using only what the earlier
steps found (never the simulator's answers).

## What runs, in order (`run.py`)

| Order | Call | Step | Gives the next step |
|---|---|---|---|
| 1 | `find_tubes` (SAM 3 on the high rack camera) | 0 | which cell holds which tube |
| 2 | `Weigher.weigh_all` | 1 | each sample's weight, from the balance |
| 3 | `solver.plan_load` | 2 | holes, balance tube targets, loading order |
| 4 | `Filler.fill`, with a cap | 3 | each balance tube's weight with its cap; the second target worked out again from the first |
| 5 | `Loader.load` | 4 | every tube in its hole (a wedged tube is backed out and slid again) |
| 6 | `camera_check`, `grading.grade`, `robot_report` | 5 | the camera check, the examiner's grade, and the robot's report beside it |

Step 0 runs first for every scene in one process (one copy of the 3.4 GB SAM 3 model); Steps 1 to 5 then run
in up to 4 processes. The lid is left open (Step 5).

## What it does when something goes wrong

- A tube wedged short of the bottom: Step 4 backs it out and slides it again, at most twice.
- A tube not seen seated by the rotor camera: left out of the robot's number and named in the report.
- An overfilled balance tube: not handled. Water cannot be taken back, so the robot reports the rotor as not
  balanced (seed 13).

## Planned at first, not built

The plan was **Gemini Robotics-ER 2 as the coordinator**: Steps 0 to 5 as functions it calls in its own
order, deciding what to do next and recovering from failures (empty and refill an overfilled tube, weigh
again when a reading looks wrong, try another hole), compared against this fixed-order run. Not built: the
Gemini quota ran out. The fixed-order run is what that comparison would have used as its baseline.
