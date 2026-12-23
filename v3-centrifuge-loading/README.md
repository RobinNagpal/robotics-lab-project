# v3: Loading a Centrifuge Safely

One robot arm weighs sample tubes and works out where to place them so a centrifuge's rotor is balanced.
When a sample has no partner, it fills a balance tube with water. Then it loads the tubes into the rotor's
slanted holes and reports whether the rotor is balanced. It all runs in a MuJoCo simulation.

![The scene](simulation-environment/images/front.png)

## Status (1 Dec 2026)

**The whole job runs end to end on 20 test scenes: 19 of 20 rotors balanced.** Every tube is found, weighed,
planned, filled, capped and loaded (75 of 75 tubes seated). The one miss (seed 13) is the pour overfilling a
small balance tube by 1.28 g, and the robot's own report catches it. The robot's report agrees with the
examiner (the simulator's true answer) on all 20 ([Step 6 results](step-6-whole-run/docs/results.md)).

**What it is built with is not what was first planned.** The plan was two AI models from the big robotics labs:
Google's **Gemini Robotics-ER 2** to see, decide and check, and Physical Intelligence's **π0.5** to move the
arm. What runs today:

| Planned | What runs now | Why |
|---|---|---|
| Gemini finds the tubes (Step 0) | **SAM 3** (Meta's free model that outlines objects in a picture) plus our rules | Gemini quota blocked since 17 Nov. SAM 3 is just as accurate on these scenes |
| Gemini plans the load (Step 2) | a **solver** (plain maths) | the solver alone gets every plan right; Gemini was to call it as a tool |
| π0.5 moves the arm (Steps 1, 3, 4) | **programmed moves**: fixed code using the bench layout and the wrist force sensor | π0.5 needs a cloud GPU. SmolVLA, a smaller model, had one short training run for Step 1 (0 of 6) |
| The arm closes the lid (Step 5) | **lid left open**; Step 5 only reports | the arm cannot reach the lid as the centrifuge stands ([lid study](step-5-close-and-report/docs/lid-reach.md)) |
| Gemini coordinates the whole run (Step 6) | fixed code calls the steps in order | Gemini quota |

Still open: the pour sometimes overfills a small balance tube and spills a few balls, so 10 of 20 scenes pass
the strict "no ball spilled" rule. What is done and what is left: **[docs/where-we-are.md](docs/where-we-are.md)**.

## Where to read

| Page | What it covers |
|---|---|
| [Where we are](docs/where-we-are.md) | **start here**: what is built, how well each step works, what is not done |
| [Problem statement](docs/problem-statement/problem-statement.md) | the task, the cameras (where each stands, what it sees), what the arm knows, what counts as success |
| [Steps](docs/solutions/steps.md) | the whole job step by step, as first planned |
| [Models](docs/libraries/models.md) | the AI models: which one is used, which were tried, which are waiting, and why |
| [Simulation environment](simulation-environment/README.md) | the scene, how to run it, the four jobs |
| [Moving racks](docs/moving-racks/plan.md) | plan only: putting a tube into a rack cell while the rack moves (what is done, the insertion model, data and time) |

## Folders

Each step folder holds its code and a `docs/` folder with `approach.md` (how it was planned) and `results.md`
(what was built and how well it works).

| Folder | What it does | Built with |
|---|---|---|
| `simulation-environment/` | the MuJoCo scene: UR5e arm, centrifuge, balance, racks, liquid as small balls | |
| `grasp-plan/` | every grip checked against every move of the job, before any step was built | |
| `step-0-find/` | which rack cells hold tubes, and what each tube is, from the cameras | SAM 3 (Gemini tested on 4 scenes, then quota) |
| `step-1-weigh/` | each sample to the balance, read its weight, back to its cell | programmed; SmolVLA first try in `learn/` |
| `step-2-plan/` | which hole each tube goes in, balance tube weights, loading order | solver |
| `step-3-fill-balance-tube/` | pour water into an empty tube until it weighs the target, then cap it | programmed |
| `step-4-load-rotor/` | each tube into its 35° hole, guided by the wrist force sensor | programmed |
| `step-5-close-and-report/` | check every tube is seated (rotor camera), report the balance; the lid stays open | programmed |
| `step-6-whole-run/` | Steps 0 to 5 in a row on 20 scenes | fixed order |
| `moving-racks/` | putting a tube into a moving rack: the insertion model (training on Kaggle) and its use in Step 1 and the whole job | MJX + Brax PPO; programmed baseline |

## Quick start

```bash
cd simulation-environment
make setup     # once: installs the environment and downloads the models
make view      # opens the scene (SEED=1 for another job)
make test
```

To run the whole job, see [Step 6's results](step-6-whole-run/docs/results.md#reproduce).
