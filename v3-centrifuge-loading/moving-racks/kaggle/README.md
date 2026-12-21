# Training on Kaggle

The insertion model trains on Kaggle's free GPU. Kaggle gives about 30 GPU hours a week, and one session can
run for up to 12 hours. This page shows how, step by step.

On this Mac's processor the same training would take about 140 hours, so it is not trained here.

## Once: set up Kaggle

1. Make a free account at [kaggle.com](https://www.kaggle.com).
2. Verify your phone number (**Settings → Phone verification**). Kaggle only gives the GPU and the
   internet to verified accounts.

## Get the code to Kaggle

The notebook needs only this folder (`v3-centrifuge-loading/moving-racks`, about 90 KB), not the whole repo.
There are two ways to get it there:

- **From GitHub** (the notebook's default). The branch must be pushed. The notebook then downloads only this
  folder. Set `BRANCH` in its first cell.
- **As a zip.** On the Mac, run `kaggle/bundle.sh`. It writes `runs/moving-racks.zip`. On Kaggle, upload it as
  a dataset: **Datasets → New Dataset**, then add the dataset to the notebook (**Add Input**). The notebook
  uses the zip when it finds one.

## Start a notebook

1. **Create → New Notebook**, then **File → Import Notebook** and choose `kaggle/train.ipynb`.
2. In the right-hand panel, under **Session options**:
   - **Accelerator**: GPU T4 x2
   - **Internet**: on

## First: a short check (about 15 minutes)

Run the cells one by one, up to and including **4. Speed test**. The speed test prints how long the full
training would take on this GPU, for example "about 9 h".

- **If it fits in 12 hours:** go on to the full training below.
- **If it does not fit:** that is fine. Training saves its progress and continues in the next session.

To try the whole pipeline once, set `SCALE = 0.02` in the first cell and run every cell. That is a short
training run, a few minutes long.

## The full training

1. Set `SCALE = 1.0`.
2. Click **Save Version → Save & Run All (Commit)**. The notebook now runs in the background. You can close
   the browser.
3. When it finishes, or after 12 hours, everything in `/kaggle/working` is kept as the version's
   **Output**.

Training saves the model every 10 million steps:

- `runs/first/policy.npz`: the model, ready for v3
- `runs/first/progress.json`: how far each stage got
- `runs/first/log.jsonl`: one line per check, with the success rate

### If 12 hours were not enough

1. Open the notebook again.
2. Click **Add Input → Your Work**, and choose the notebook's last version.
3. Click **Save & Run All** again.

Cell 5 copies the earlier session's `runs/first` into this session. Training then continues from its last
save.

## When it is done

1. From the version's **Output**, download these files:
   - `runs/first/policy.npz`
   - `runs/first/log.jsonl`
   - `runs/first/eval_model.json`
   - `runs/first/eval_baseline.json`
2. Put them in `v3-centrifuge-loading/moving-racks/runs/first/` on the Mac.
3. Run the trained model in v3 (on the Mac, no GPU needed):

```bash
cd v3-centrifuge-loading/moving-racks
make v3-step1 POLICY=runs/first/policy.npz SEEDS="0 1 2 3"   # Step 1 with the moving rack
make v3-whole POLICY=runs/first/policy.npz SEEDS="0 1 2 3"   # the whole job
```

The same commands with `POLICY=baseline` run the programmed baseline, for comparison.
