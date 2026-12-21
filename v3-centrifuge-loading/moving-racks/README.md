# v3 Moving Racks: the Insertion Model

The code for putting a tube into a cell of a rack that is moving. It has two parts:

- **training** of the insertion model: trial and error on a GPU, with MJX and Brax PPO;
- **using the model in v3**: in Step 1 and in the whole job.

The plan and how it was built: [docs/moving-racks/](../docs/moving-racks/).

| Folder | What it is | Runs in |
|---|---|---|
| `insertion/` | training: the shared code (`core.py`), the training scene, the environment, PPO, the programmed baseline, evaluation, the model's NumPy runner | this folder's pixi environment (JAX); Kaggle's GPU |
| `v3/` | v3: the moving rack and the tracker, the placer (pick and put back), Step 1 and the whole job with the moving rack | v3's `simulation-environment` (NumPy only) |
| `kaggle/` | the notebook and the steps for training on Kaggle | Kaggle |
| `tests/` | the shared code gives the same answers in NumPy and JAX; the NumPy runner matches Brax; the sizes match v3's | here |

```bash
make setup                     # once
make test
make smoke                     # a tiny training run on the CPU (about 4 min)
make v3-step1 SEEDS="0 1"      # v3's Step 1 with the sample rack moving (the baseline; POLICY=... for a model)
make v3-whole SEEDS="0"        # v3's whole job with it
```

Training itself runs on Kaggle: [kaggle/README.md](kaggle/README.md).
