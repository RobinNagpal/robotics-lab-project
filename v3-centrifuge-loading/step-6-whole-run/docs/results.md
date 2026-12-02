# Step 6 Results: The Whole Job (programmed)

How it was planned: [approach.md](approach.md) (with Gemini as the coordinator; Gemini is blocked, so this is
the programmed version). Measured 2026-11-30, with capped balance tubes and the racks fixed to the table.
Script: `run.py`; raw results: `results/whole_run.json` (the 2026-11-23 run, before the caps:
`results/whole_run_before_capping.json`; the first run, with the seed 0 wedge: `results/whole_run_first.json`).

## Where we are (read this first)

- **19 of 20 scenes loaded and balanced end to end**: every tube found, every sample weighed, the load
  planned, every balance tube filled and capped, all 75 tubes seated in their planned holes. 19 rotors are
  balanced (0.05 to 0.67 g, limit 1.0 g). Each step used only what the earlier steps found.
- **The miss, seed 13, is Step 3's pour**: its one balance tube needed only about 4 g of water, and the last
  round, meant to add about 6 balls, brought 10. The tube weighed 18.60 g against 17.32 g planned, so the
  rotor is 1.28 g out. No other hole layout balances those weights (the best is the same 1.28 g). The robot
  reports it: "NOT balanced: 1.29 g out".
- **The robot's own report agrees with the examiner on all 20**: within 0.011 g, the same verdict on all 20,
  and its camera check saw every tube seated.
- **10 of 20 with no ball spilled at all** (the simulator's strict rule). The misses are the 10 jobs with balance
  tubes: Step 3's pour spills 2 to 23 balls on 9 of them (73 in all), and seed 13 is not balanced.
- **The lid stays open**: as the centrifuge stands, the arm cannot reach to push it shut
  ([lid-reach.md](../../step-5-close-and-report/docs/lid-reach.md)).
- About 3.5 minutes per scene on this Mac (6 to 7 for jobs with two balance tubes).

**What changed since the 2026-11-23 run (20 of 20):**

- **Balance tubes are capped (2026-11-24).** Step 3 puts a spare cap on each balance tube once it is filled,
  and Step 4 loads it by the cap like a sample
  ([Step 3's notes](../../step-3-fill-balance-tube/docs/approach.md#the-cap-the-whole-run)). The planner adds
  the cap's 2 g to a balance tube's limits, and the pour stops once within 0.4 g.
- **The racks are fixed to the table (2026-11-30)**, after the caps made seed 11 blow up (problem 3 below).

## What runs, in order

| Step | What | Uses |
|---|---|---|
| 0 Find | SAM 3 outlines the tubes in the high rack camera's picture; our rules say what each is (sample and its colour, water, empty) and which cell it stands in | the picture, the bench layout |
| 1 Weigh | every sample Step 0 found, on the balance, then back to its cell | Step 0's cells |
| 2 Plan | holes, balance tube weights, loading order | Step 1's readings |
| 3 Fill | each balance tube in the plan: an empty tube Step 0 found, water from a water tube it found; the second tube's target worked out again from the first's reading; then a spare cap on it | Steps 0 and 2, the balance |
| 4 Load | every tube into its hole in the plan's order (force-guided slide; a wedged tube is backed out and slid again with a looser grip) | Steps 0 and 2 |
| 5 Report | the rotor camera's depth picture checks every tube is seated; the robot's balance number from its own readings; the examiner's from the simulator | Steps 1 to 4, the rotor camera |

Gemini Robotics-ER was planned for Step 0 (finding), Step 2 (planning) and Step 6 (coordinating). Without it,
Step 0 uses SAM 3 (as good on these scenes: [Step 0 results](../../step-0-find/docs/results.md)), and the
plan and the order of the steps are fixed code.

## Results, seeds 0 to 19 (5 of each job)

| | Result |
|---|---|
| Step 0: every tube found, kind and colour right | **20 of 20** scenes (140 tubes) |
| Step 1: weighing error | median 0.002 g, at most 0.006 g (60 samples) |
| Step 3: balance tubes within 0.5 g of the plan (with the cap) | 14 of 15 (seed 13: 1.28 g over) |
| Step 4: tubes seated in their planned holes | **75 of 75** |
| Rotor balanced (examiner) | **19 of 20**; median 0.33 g, worst balanced 0.67 g; seed 13 1.28 g |
| Robot's number against the examiner's | median 0.004 g apart, at most 0.011 g; same verdict on all 20 |
| Robot's camera check: how far each tube's top is from where a seated one would be | 0.7 to 1.4 mm (75 tubes): all seen seated |
| No ball spilled | 10 of 20 (the 10 jobs without balance tubes) |
| Time per scene | median 209 s on this Mac (281 s simulated) |

By job:

| Job | Scenes | Loaded and balanced | No spill |
|---|---|---|---|
| pairs | 5 | 5 | 5 |
| odd one (1 balance tube) | 5 | 4 (seed 13 overfilled) | 0 |
| triangle | 5 | 5 | 5 |
| mismatch (2 balance tubes) | 5 | 5 | 0 |

## Problems the whole run found, and their fixes

Running the steps together found things the steps alone had not.

1. **A tube wedged short of the bottom, and the robot did not notice (seed 0, first run).** Step 1's real
   readings gave a slightly different plan from Step 4's test (holes 0, 1, 3, 4). The last tube, 3° crooked in
   the fingers, wedged 12 mm short of the bottom of hole 4. The hole forgives about 1.4°, and the firm grip
   (the pads now resist twisting) kept it from lining itself up. It crept in by pausing 76 times, the "bottom"
   rule fired falsely, and letting go of the wedged tube blew the simulation up. The robot still reported
   "Balanced: 0.38 g"; the examiner measured 35 g out.
   - **Fix 1 (Step 4):** a slide that keeps pausing inside the hole (more than 25 pauses, or 1.5 s in all) is
     wedged. Back out 15 mm, loosen the grip to a light 0.5 mm squeeze, slide again; at most twice, then stop
     without letting go. Seed 0 now seats on the first retry.
   - **Fix 2 (Step 5):** the robot checks with the rotor camera before it reports. From the depth picture, the
     top of whatever stands on each hole's axis must be within 3 mm of where a seated tube's top would be. On
     test scenes it measures a tube held 4, 8 and 12 mm high as 4.4, 8.4 and 12.4 mm (seated: 0.4 to 0.8 mm),
     and finds nothing in an empty hole. A tube not seen seated is left out of the number and named in the
     report.
2. **Step 3's spills** count against the strict rule: 2 to 23 balls on 9 of the 10 jobs with balance tubes
   (bouncing out of the balance tube during big bursts; [Step 3 results](../../step-3-fill-balance-tube/docs/results.md)).
   Not fixed.
3. **A sleeping water tube flew off the table (seed 11, after the caps).** MuJoCo stops simulating bodies at
   rest ("asleep") until something touches them. The racks were free bodies, so a rack and every tube
   standing in it were one group: touching any of them woke them all in the same step. On seed 11, while the
   arm stood the second water tube back in supply cell 3, water tube 0 in cell 0 (asleep since it was put back
   two minutes earlier, 18 cm away) woke with the rack and jumped to 17 m/s within 15 ms. It knocked the capped
   balance tube out of cell 5, and Step 4 stopped: "no tube stands at [0.23 0.39]". The rack had woken and
   slept again four times before without harm: it is rare and chaotic (the same moment replayed with every
   body awake goes fine), and the caps had only changed Step 3's timing enough to land on it.
   - **Fix (scene):** the racks are part of the world, not free bodies
     ([racks.py](../../simulation-environment/centrifuge_scene/racks.py)). Each tube now sleeps and wakes on
     its own, so setting one tube back wakes nothing else. The cheaper-looking fix, racks that never sleep,
     makes the simulation about 20 times slower. What is lost: a careless arm can no longer push a rack. The
     current Steps 1 and 3 knock nothing (their evaluations check every rack and tube); Step 1 once knocked a
     rack, with a too-hard grip since fixed. A hit now shows as a collision, not a moved rack. Step 1's test B now moves the rack in the
     model instead of in the state. All the scene's and steps' tests pass.
4. **Overfilling a small balance tube (seed 13).** It needs only about 12 balls; the pour brought 2, then 4,
   then 10 while about 6 were wanted (balls come in bursts of up to 20 from about 82°). Poured water cannot be
   taken back, and no hole layout balances the tubes as they are. Before the rack fix this seed happened to
   land 0.30 g over; the fix changed the run's path enough to land on a big burst. The robot reports the
   imbalance. Not fixed: it needs a gentler pour for the last few balls (Step 3's open problem).

## What is not done

- **The lid.** Out of reach as the centrifuge stands; the options are in
  [lid-reach.md](../../step-5-close-and-report/docs/lid-reach.md).
- **Gemini** as the coordinator, and in Steps 0 and 2: not built (Gemini quota).
- **Learned models** in the arm's steps: SmolVLA had one short run for Step 1 (0 of 6,
  [smolvla-first-run.md](../../step-1-weigh/docs/smolvla-first-run.md)). Everything here is programmed.
- **Bench changes the robot must cope with** (racks or balance moved): Step 1's test B showed the programmed arm
  refuses safely there. This run uses the layout as drawn.

## Reproduce

```bash
cd v3-centrifuge-loading/step-6-whole-run
export PYTHONPATH=$PWD/../step-0-find:$PWD/../step-1-weigh:$PWD/../step-2-plan:$PWD/../step-3-fill-balance-tube:$PWD/../step-4-load-rotor:$PWD/../step-5-close-and-report:$PWD/../simulation-environment
pixi run -e sam --manifest-path ../simulation-environment/pixi.toml python run.py --workers 4   # about 25 min (55 on 2)
```

The `sam` environment has SAM 3 (PyTorch). Step 0 runs first for every scene in one process (one copy of the
3.4 GB model); Steps 1 to 5 then run in up to 4 processes.
