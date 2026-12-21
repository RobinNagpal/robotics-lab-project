# Training on Kaggle

The insertion model trains on Kaggle's free GPU. Kaggle gives about 30 GPU hours a week, and one session can
run for up to 12 hours. This page shows how, step by step.

On this Mac's processor the same training would take about 140 hours, so it is not trained here.

## Once: set up Kaggle

1. Make a free account at [kaggle.com](https://www.kaggle.com).
2. Verify your phone number (**Settings → Phone verification**). Kaggle only gives the GPU and the
   internet to verified accounts.

## Get the code to Kaggle: upload the zip as a dataset

The notebook needs only this folder (`v3-centrifuge-loading/moving-racks`, about 90 KB), not the whole repo.

1. On the Mac, make the zip: `v3-centrifuge-loading/moving-racks/kaggle/bundle.sh`. It writes
   `v3-centrifuge-loading/moving-racks/runs/moving-racks.zip`.
2. On Kaggle: **+ Create → New Dataset**. Drop in `moving-racks.zip`, give it a title (for example
   `moving-racks-code`), leave it **Private**, and click **Create**. Kaggle may unpack the zip into a folder;
   the notebook works either way.

When the code changes, make a new zip and add it as a **new version** of the same dataset (the dataset's page:
**New Version**).

(The other way, without a zip: the notebook gets the folder from GitHub if no dataset is attached. That needs
the branch pushed.)

## Start the notebook

1. **+ Create → New Notebook**.
2. **File → Import Notebook**, and choose `v3-centrifuge-loading/moving-racks/kaggle/train.ipynb`
   (on the Mac).
3. In the right-hand panel:
   - **Input → + Add Input → Datasets → Your Datasets**: choose `moving-racks-code`.
   - **Session options → Accelerator**: **GPU T4 x2**.
   - **Session options → Internet**: **on** (the notebook installs four packages).

## First: a check (about 15 minutes)

The settings cell has `TRAIN = False`: the notebook then only checks things and does not train. Click
**Run All** and watch:

- **Cell 1** (after the settings cell) prints `code from the dataset: ...` and the folder's files.
- **Cell 2** installs the packages (2 to 3 minutes; red warnings about other packages are fine).
- **Cell 3** prints two GPU devices (`CudaDevice(id=0), CudaDevice(id=1)`) and `4 passed`.
- **Cell 4**, the speed test, prints how fast the training scene runs and how long the full training would
  take on this GPU. **Please send me these lines** (or a screenshot).

If any cell shows an error, send me a screenshot of it.

## The full training (only after the check)

1. In the settings cell set `TRAIN = True` (and `SCALE = 1.0`).
2. Click **Save Version** (top right) **→ Save & Run All (Commit) → Save**. The notebook now runs in the
   background on Kaggle; you can close the browser. Its progress is on the version's page (**Logs**).
3. When it finishes, or after 12 hours, everything in `/kaggle/working` is kept as the version's **Output**.

Training saves the model every 10 million steps:

- `runs/first/policy.npz`: the model, ready for v3
- `runs/first/progress.json`: how far each stage got
- `runs/first/log.jsonl`: one line per check, with the success rate

### If one session was not enough

Kaggle stops a session at 12 hours, so training stops by itself before 11 (`HOURS = 11`), right after a save.
The log's last lines then say `NOT FINISHED: run again ... to go on`. To go on:

1. Open the notebook again (**Your Work → the notebook → Edit**).
2. In the right-hand panel: **+ Add Input → Your Work → Notebooks**, and choose this same notebook. That
   attaches its last version's output (the saves in `runs/first`).
3. **Save Version → Save & Run All (Commit) → Save** again.

Cell 5 copies the earlier session's `runs/first` into this session, and training goes on from its last save.
Repeat until the log ends with `finished:`. Kaggle gives about 30 GPU hours a week.

## When it is done

1. Open the finished version, **Output** tab, and download **`results_first.zip`** (the model `policy.npz`,
   the training log, the scores of the model and of the baseline).
2. Unpack it into `v3-centrifuge-loading/moving-racks/runs/first/` on the Mac.
3. Run the trained model in v3 (on the Mac, no GPU needed):

```bash
cd v3-centrifuge-loading/moving-racks
make v3-step1 POLICY=runs/first/policy.npz SEEDS="0 1 2 3"   # Step 1 with the moving rack
make v3-whole POLICY=runs/first/policy.npz SEEDS="0 1 2 3"   # the whole job
```

The same commands with `POLICY=baseline` run the programmed baseline, for comparison.
