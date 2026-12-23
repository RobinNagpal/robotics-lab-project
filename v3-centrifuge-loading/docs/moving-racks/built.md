# Moving Racks in v3: What Is Built (21 Dec 2026)

**Status: everything is built and runs in v3's whole job, with the programmed baseline where the model will
go. The insertion model is trained (23 Dec, on Kaggle) and beats the baseline in the training scene, but in v3 it
does worse than the baseline (13 of 16 tubes seated, against 16 of 16), so v3 keeps the baseline for now.** How it is tested and the results: [insertion-results.md](insertion-results.md). The plan:
[plan.md](plan.md). How the model learns, in plain words (for newcomers to ML):
[how-the-model-learns.md](how-the-model-learns.md). The code: [moving-racks/](../../moving-racks/README.md).

## In short

- **The model fits into v3 already.** The insertion model reads 22 numbers and gives 5. The programmed
  baseline reads and gives exactly the same, and it already runs in v3's Step 1 and in the whole job. A
  trained model goes in the same place: `POLICY=runs/first/policy.npz` instead of `POLICY=baseline`.
- **Training matches v3.** The training scene was measured against v3's arm (how fast it follows, how
  stiff it is, how weak the grip is), and the code that turns sensor readings into the model's input, and
  the model's output into arm moves, is the same code in both (tests check it).
- **Results so far** (the baseline): in the training scene 63 of 64 tries seated with the rack moving (64 of 64 with
  it still); in v3's Step 1 with the sample rack moving, 16 of 16 tubes put back and seated on 5 seeds, the
  rack moving during 11 of the 16 insertions (up to 4.6 cm); the whole job loaded and balanced on 3 of 3 seeds, right with nothing spilled on 2 (the third
  spilled water in Step 3's pour, an old v3 problem: it spills there in v3's normal run too).

## The pieces

| Piece | Learned or written | Where |
|---|---|---|
| Moving rack | written: a script slides the rack, in v3 and in training alike | `v3/rack.py`, `insertion/core.py` |
| Rack tracker | **stand-in**: the true place, made late (0.02 to 0.14 s), offset (up to 0.7 mm) and noisy, as a camera would be | `v3/rack.py` |
| Reach (pick, above the cell, down to the hand-over, up) | written: follows the cell as the tracker sees it | `v3/place.py` |
| Controller | written: the lead for the arm's lag, the limit on speed changes, softness | `insertion/core.py` |
| Hard force limit | written: 8 N, the insertion stops | `insertion/core.py`, `v3/place.py` |
| **Insertion model** | **learned** (trial and error), the last 8 cm | `insertion/` (training), `insertion/policy.py` (runs it in v3) |
| Programmed baseline | written: the number to beat, and a stand-in for the model | `insertion/baseline.py` |

## How the training is made to match v3

Training does not use v3's whole arm: only a hand holding the tube, above one rack cell. That makes each try
many times cheaper. The model only decides where the hand goes next. v3's arm program then turns that into
joint moves, as it already does. So the training hand must behave like v3's hand. It was measured on v3:

| Measured on v3's arm | Used in training |
|---|---|
| The arm follows a new aim slowly: a 2 mm step is 62 % done after 0.2 s | the hand follows its aim the same way (0.06, 0.15, 0.41, 0.77, 1.27 mm after 10, 20, 50, 100, 200 ms; v3: 0.06, 0.15, 0.41, 0.76, 1.24) |
| The hand gives 0.5 mm under a 2 N push (about 4000 N/m) | the hand's stiffness, 4000 N/m |
| The wrist sensor is 14.9 cm above the pinch point; the gripper weighs 1.05 kg | the same |
| The grip starts to slip at about 2 to 5 N along the tube | a push along the tube over 3 to 5 N ends the try as "slipped" |
| An upward push on the tube lowers the sensor's reading | push = minus (reading − reading with the hand still) |
| The tube's outline (16 flat sides) and the rack's holes, plates and seat | the same sizes (a test checks them against v3's settings) |

And these are **the same code** in training and in v3 (tests check that NumPy and JAX give the same answers):
the controller, the model's input, the rack's motion scripts, and the tracker's and sensor's errors.

**Different each try** (so the model does not depend on one exact case): the rack's moves (when, which way,
how fast, smooth or jerky, 1 to 3 moves), the tracker's delay, offset and noise, the sensor's offset and
noise, the start (1 to 4 cm above the rack, up to 2 mm off the cell), friction, the tube's weight (15 to
60 g), the hand's stiffness, lag and weight, the grip's tilt spring.

## What the model gets and gives

**Gets** (50 times a second): the push and twist from the wrist sensor; the tip's height above where it rests;
where the cell's centre is from the tip (from the tracker); the rack's speed (tracker); the hand's speed; how
far the hand is behind its aim; its own last action. 22 numbers.

**Gives:** sideways speed (2), up or down speed, how soft to be sideways, and let go. The controller turns
these into the arm's aim: it aims 0.2 s ahead (the arm's lag), changes speed at most 0.5 m/s² (a sudden change
jolts the hand), and moves the hand with the push as much as the softness says. "Let go" works only with the
tip within 4 mm of resting; higher up the fingers ignore it (a fixed rule, like the 8 N limit).

## The points (what training rewards)

In plain words, with pictures and short clips: [reward-system.md](reward-system.md).

| | Points (since 22 Dec) | First run (21 Dec) |
|---|---|---|
| Each mm the tip goes down | + 0.03 | + 0.01 |
| Off the cell's centre while above the rack | − 0.01 per 2 mm (at most − 0.03), each decision | − 0.1 per 2 mm |
| Push over 1 N | − 0.01 per N, each decision | − 0.05 |
| Leaning | − 0.01 per 3°, each decision | − 0.1 |
| Each decision | − 0.005 | − 0.01 |
| Let go, and the tube rests in its seat 0.5 s later | **+ 20** | + 10 |
| Let go, and it does not | − 3 | − 3 |
| Over 8 N; slipped in the grip; leaning over 8°; far off; (dropped: now prevented) | − 10, the try ends | − 5 |
| 8 s and not let go | − 5 | − 2 |

Training values a point by when it comes: one 1 s later counts 0.995^50 = 0.78 as much (the *discount*, 0.995;
the first run had 0.99, which made a point 1 s later count 0.6). What each simple behaviour earns, with the
discount (64 tries each, stage 1's rack):

| Behaviour | Ends | First run's points | Now |
|---|---|---|---|
| The programmed baseline | 64 seated | − 2.3 | **+ 5.2** |
| Straight down at full speed, never lining up | 35 seated, 16 not seated, 13 failed | (not measured) | + 3.7 |
| Hover: follow the cell, never go down | 64 timeouts | − 4.2 | − 2.1 |
| Random moves (a new model) | first run: 64 dropped within 5 decisions; now: 57 timeouts, 7 failed, 0 dropped | − 5.3 | − 6.3 |
| Let go at once | first run: dropped; now: the fingers wait until 4 mm, then 64 seated | − 5.1 | + 5.3 |

With the first points, letting go at once (− 5.1) was hardly worse than a perfect insertion (− 2.3) and better
than anything clumsy, and a new model let go by chance within 5 decisions anyway: the first Kaggle run learned
to let go at the very first decision (10 M steps, every try 1 decision long). Now going down pays at every
stage, even done crudely, and failing is the worst outcome.

## Problems found while building, and what was done

| Problem | Fix |
|---|---|
| The grip's friction (to let the tube slip) made the tube creep 12 mm out of a 4 N grip; holding still needs about 10 times the solver work: too slow for training | the grip stays firm in training; a push along the tube past the grip's limit ends the try as "slipped" |
| The training hand was much lighter than v3's arm: a sudden move jolted the tube out of the grip | the hand's weight, stiffness and lag fitted to v3 (the table above) |
| The sensor's zero was taken while the hand was already moving: a false 0.7 N push all the try | the zero is the still hand's reading (training: from the weights; v3: 0.3 s holding still, following the rack) |
| A sudden speed change, through the 0.2 s lead, jumped the aim 4 mm: a false push of 1.4 N | the controller changes speed at most 0.5 m/s² |
| The first, untrained models "seated" 75 to 100 % of tries in 0.5 s: they let go 7 cm up and the tube fell into its cell | letting go more than 5 mm up counts as dropped, a failure (v3's Step 1 lets go 2 mm up) |
| A sleeping tube does not notice its rack move (MuJoCo cannot wake it) | in a moving rack, the tubes and their balls never sleep (the simulation then runs at about 1.4 s per simulated second) |
| Picking from the moving rack: the fingers closed on the cap while the rack moved, off-centre (the open fingers have 5 mm each side; the tracker can be 4 mm behind). The tube came up, then fell out on the way to the balance (seeds 2 and 4: a tube on the table, balls spilled) | before going down to pick, the arm waits over the cell, following it, until the tracker sees the rack still (at most 10 s; it pauses between moves). Seeds 2 and 4 then: every tube seated, nothing spilled |
| Brax 0.14.2 does not run with the newest JAX (0.12) | JAX pinned to 0.9.2, the version of Brax's time |
| The first Kaggle run (22 Dec) learned to let go at once: after 10 M steps every try ended at its first decision, dropped (the points, above) | "let go" works only near the bottom; new points; discount 0.995; training stops by itself if the tries get very short, or if under 5 % are seated at the end of stage 1; the notebook gets the code from GitHub and checks its version |

## Changes to v3 (all optional: nothing changes when they are not used)

- `simulation-environment`: `scene.build(..., moving_racks=...)` and `racks.add_rack(..., moving=...)`.
- `step-1-weigh/test_scenes.py`: `build(..., moving_racks=...)`.
- `step-6-whole-run/run.py`: `run_seed` takes an optional third item (the moving rack and the policy).

In the whole job, the sample rack moves during Step 1. After Step 1 it finishes its move and stays still, and
the bench layout's record of where it stands is set to where the tracker sees it. Steps 2 to 5 then work as
before, from there (Step 4 picks the samples from the moved rack).

## Results so far: the programmed baseline

| Test | Result |
|---|---|
| Training scene, rack still (64 tries) | 64 of 64 seated |
| Training scene, rack moving at every height, smooth and jerky, up to 3 cm/s (64 tries) | 63 of 64 seated (1 leaned over 8°); push at most 1.3 N in the middle try |
| v3 Step 1, sample rack moving, seeds 0 to 4 | 16 of 16 tubes put back and seated, every sample weighed, nothing else moved, nothing spilled; the rack moved during 11 of the 16 insertions (up to 46 mm); the strongest push 3.8 N; each insertion about 5 s |
| v3 whole job, sample rack moving in Step 1, seeds 0, 1, 2 | 3 of 3 loaded and balanced; every tube of the moving rack seated after Step 1; Step 4 picked the samples from where the rack had moved (12 mm away on seed 0). Right with nothing spilled: 2 of 3. Seed 1 spilled 11 balls in Step 3's water pour (the rack still; its Step 1 alone spills nothing). Seed 1 fails in v3's normal whole run too, on 2 balls from the same pour |

These are small tests (a few seeds): enough to show that every piece works and fits, not yet a measure of
how often it works. The full tests come with the trained model, next to the baseline.

## Not done yet

- **Make the trained model work in v3.** The training is done (the first run, 22 Dec, failed, above; the second
  finished on 23 Dec), but in v3 the model seats fewer tubes than the baseline ([results](insertion-results.md)).
- **The camera tracker.** The stand-in gives the true place with a camera's delay and errors.
- **The rack moves only in Step 1.** In Steps 3 and 4 it stands still (their picks do not follow a moving rack).
- **In training, the grip does not slip.** A push that would make it slip ends the try instead.
