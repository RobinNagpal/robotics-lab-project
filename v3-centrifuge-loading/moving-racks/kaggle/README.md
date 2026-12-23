# Training on Kaggle

The insertion model trains on Kaggle's free GPU. Kaggle gives about 30 GPU hours a week, and one session can
run for up to 12 hours. This page shows how, step by step.

On this Mac's processor the same training would take about 140 hours, so it is not trained here.

## Once: set up Kaggle

1. Make a free account at [kaggle.com](https://www.kaggle.com).
2. Verify your phone number (**Settings → Phone verification**). Kaggle only gives the GPU and the
   internet to verified accounts.

## The code: from GitHub (the notebook gets it itself)

The notebook clones the branch `v3-moving-racks-plan` (`SOURCE = "github"` in its settings) and prints the
commit it got. So the code on Kaggle is always what is pushed, and nothing has to be uploaded. It then checks
the code's version (`insertion/__init__.py`, `NEED_VERSION` in the settings) and stops at once if it is an
older one.

(The other way, `SOURCE = "dataset"`: make the zip on the Mac with `kaggle/bundle.sh`, upload it as a dataset,
attach it to the notebook. Then a new zip must be uploaded as a new version after every change.)

## Start the notebook

1. **+ Create → New Notebook** (or open the existing one: **Your Work → train → Edit**).
2. **File → Import Notebook**, and choose `v3-centrifuge-loading/moving-racks/kaggle/train.ipynb` (on the
   Mac). This replaces the notebook's cells with the newest ones.
3. In the right-hand panel, **Session options**: **Accelerator: GPU T4 x2**, **Internet: on** (it clones the
   code and installs four packages). No input needs to be attached.

## The check (once, done 21 Dec)

With `TRAIN = False` the notebook only checks things (the code, the packages, both GPUs, the tests) and runs
the speed test, then stops. It was done on 21 Dec: both T4s, tests passed.

## The full training

1. The settings cell: `TRAIN = True`, `SCALE = 1.0`, `NAME = "full2"` (already so in the notebook).
2. **Save Version → Save & Run All (Commit) → Save**. It runs in the background; the browser can be closed.
   Progress: the version's page, **Logs**.

**What the log should show:**

- within 2 minutes: `code from GitHub: v3-moving-racks-plan <commit>` and `code version: 2`;
- a few minutes later: two GPU devices and the tests passed;
- `starting fresh`, then `insertion code version 2; devices: ...`;
- about every 45 minutes, a line with `"stage": 1, "step": ...` (the score of 256 tries) and `saved ...`. In
  it, `eval/episode_seated` (the share of tries seated) should rise, and `eval/avg_episode_length` (decisions
  per try) should stay well above 20.

**It stops by itself** (the log says `NOT LEARNING, stopped: ...`) if the tries become very short (under 20
decisions on average: the model ends them on purpose, as the first run did) or if under 5 % of the tries
are seated when stage 1 ends (30 M steps, about 2 hours). Then nothing needs doing on Kaggle: send me the log.

Training saves the model every 10 million steps (about 45 minutes):

- `runs/full2/policy.npz`: the model, ready for v3
- `runs/full2/progress.json`: how far each stage got (and `"finished": true` at the end)
- `runs/full2/log.jsonl`: one line per save, with the score

### If one session was not enough

The full training takes about 11 hours on the GPU, so it may need a second, short session. Kaggle stops a
session at 12 hours, so training stops by itself before 11 hours (`HOURS`), right after a save, and the log's
last lines say `NOT FINISHED: run again ... to go on`. (The scoring against the baseline then waits for the
end: it runs only once training has finished, with 45 minutes of the session left.) To go on:

1. Open the notebook again (**Your Work → the notebook → Edit**).
2. In the right-hand panel: **+ Add Input → Your Work → Notebooks**, and choose this same notebook. That
   attaches its last version's output (the saves in `runs/full2`). Keep `NAME = "full2"`.
3. **Save Version → Save & Run All (Commit) → Save** again.

Cell 5 copies the earlier session's `runs/full2` into this session, and training goes on from its last save.
When the log ends with `finished:`, the notebook scores the model and the baseline (about 30 minutes) and
packs the results. Kaggle gives about 30 GPU hours a week.

## When it is done

1. Open the finished version, **Output** tab, and download **`results_full2.zip`** (the model `policy.npz`,
   the training log, the scores of the model and of the baseline).
2. Unpack it into `v3-centrifuge-loading/moving-racks/runs/full2/` on the Mac.
3. Run the trained model in v3 (on the Mac, no GPU needed):

```bash
cd v3-centrifuge-loading/moving-racks
make v3-step1 POLICY=runs/full2/policy.npz SEEDS="0 1 2 3"   # Step 1 with the moving rack
make v3-whole POLICY=runs/full2/policy.npz SEEDS="0 1 2 3"   # the whole job
```

The same commands with `POLICY=baseline` run the programmed baseline, for comparison.
