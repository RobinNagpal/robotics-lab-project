"""Train the spill network (spill.net) on the recorded pours (spill.record).

    python -m spill.train --minutes 15 --name first

Loss: the dot map against the true one (where each ball is), plus the count against the true count. After
every epoch the validation pours are scored; the weights with the smallest count error are kept as
runs/spill/<name>/best.pt, and the scores per epoch go to runs/spill/<name>/results.csv. It stops after the
last epoch that fits in ``--minutes``.

Runs so far (same data): "first", a fixed learning rate (kept: validation error 0.50 balls); "decay", the
learning rate falling to 0 (cosine): 0.66, worse.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Pours
from .net import SCALE, SpillNet, count

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "spill"
THREADS = 4  # CPU threads: at most 4 cores on this Mac (CLAUDE.md)
COUNT_WEIGHT = 0.05


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def predict(net: SpillNet, data: Pours, dev: str, batch: int = 32) -> np.ndarray:
    """The count for every picture."""
    net.eval()
    out = []
    with torch.no_grad():
        for x, _, _ in DataLoader(data, batch_size=batch, shuffle=False):
            out.append(count(net(x.to(dev))).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--decay", action="store_true", help="learning rate falls to 0 over --minutes (cosine)"
    )
    parser.add_argument("--name", default="", help="a subfolder of runs/spill for this run")
    args = parser.parse_args()
    out = OUT / args.name if args.name else OUT
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    dev = device()
    train, val = Pours("train", jitter=True), Pours("val")
    print(
        f"train {len(train)} pictures ({len(train.files)} pours), val {len(val)} ({len(val.files)}), on {dev}"
    )
    net = SpillNet().to(dev)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    out.mkdir(parents=True, exist_ok=True)
    rows, best = [], float("inf")
    t0 = time.time()
    epoch_s = None
    epoch = 0
    while True:
        t = time.time()
        if epoch_s is not None and (t - t0 + epoch_s) / 60 > args.minutes:
            break
        epoch += 1
        net.train()
        total = 0.0
        for x, dots, n in loader:
            if args.decay:
                share = min(1.0, (time.time() - t0) / 60 / args.minutes)
                for g in opt.param_groups:
                    g["lr"] = args.lr * 0.5 * (1 + np.cos(np.pi * share))
            x, dots, n = x.to(dev), dots.to(dev), n.to(dev)
            pred = net(x)
            loss = torch.mean((pred - dots * SCALE) ** 2) + COUNT_WEIGHT * torch.mean(
                torch.abs(count(pred) - n)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        p = predict(net, val, dev)
        err = np.abs(p - val.count)
        row = dict(
            epoch=epoch,
            loss=round(total / len(loader), 4),
            val_err=round(float(err.mean()), 3),
            val_exact=round(float((np.round(p) == val.count).mean()), 3),
            minutes=round((time.time() - t0) / 60, 1),
        )
        rows.append(row)
        print(row, flush=True)
        if row["val_err"] < best:
            best = row["val_err"]
            torch.save(net.state_dict(), out / "best.pt")
        epoch_s = time.time() - t
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "train.json").write_text(
        json.dumps(dict(vars(args), device=dev, best_val_err=best, epochs=epoch), indent=1)
    )
    print(f"best val count error {best:.3f}")


if __name__ == "__main__":
    main()
