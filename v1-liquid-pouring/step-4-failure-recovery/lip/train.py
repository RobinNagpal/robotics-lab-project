"""Train the lip network (lip.net) for one camera on the recorded pours (lip.record).

    python -m lip.train --camera pour --minutes 7 --name first
    python -m lip.train --camera lip --minutes 7 --name first

Loss: each heat map against the target blob (cross-entropy), plus the distance in pixels between the point
the network gives and the true one (weighted by PX_WEIGHT). After every epoch the validation pours are
scored; the weights with the smallest mean point error are kept as runs/lip/<name>/<camera>.pt, the scores
per epoch go to runs/lip/<name>/<camera>.csv. It stops after the last epoch that fits in ``--minutes``.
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

from .data import LipPictures, heat_maps
from .net import LipNet, soft_argmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "lip"
THREADS = 4  # CPU threads: at most 4 cores on this Mac (CLAUDE.md)
PX_WEIGHT = 0.1


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def predict(net: LipNet, data: LipPictures, dev: str, batch: int = 64) -> np.ndarray:
    """The two points (n, 2, 2) for every picture, in pixels."""
    net.eval()
    out = []
    with torch.no_grad():
        for x, _ in DataLoader(data, batch_size=batch, shuffle=False):
            out.append(soft_argmax(net(x.to(dev)))[0].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--camera", choices=("pour", "lip"), required=True)
    parser.add_argument("--minutes", type=float, default=7)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--name", default="first", help="a subfolder of runs/lip for this run")
    args = parser.parse_args()
    out = OUT / args.name
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    dev = device()
    train, val = LipPictures("train", args.camera, jitter=True), LipPictures("val", args.camera)
    print(f"{args.camera} camera: train {len(train)} pictures, val {len(val)}, on {dev}")
    net = LipNet().to(dev)
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    out.mkdir(parents=True, exist_ok=True)
    rows, best = [], float("inf")
    t0, epoch_s, epoch = time.time(), None, 0
    while True:
        t = time.time()
        if epoch_s is not None and (t - t0 + epoch_s) / 60 > args.minutes:
            break
        epoch += 1
        net.train()
        total = 0.0
        for x, pts in loader:
            x, pts = x.to(dev), pts.to(dev)
            scores = net(x)
            pred, logp = soft_argmax(scores)
            target = heat_maps(pts, scores.shape[-1])
            ce = -(target * logp).sum(dim=(-2, -1)).mean()
            px = (pred - pts).norm(dim=-1).mean()
            loss = ce + PX_WEIGHT * px
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        err = np.linalg.norm(predict(net, val, dev) - val.points, axis=-1)  # (n, 2)
        row = dict(
            epoch=epoch,
            loss=round(total / len(loader), 4),
            val_px=round(float(err.mean()), 3),
            val_lip_px=round(float(err[:, 0].mean()), 3),
            val_centre_px=round(float(err[:, 1].mean()), 3),
            minutes=round((time.time() - t0) / 60, 1),
        )
        rows.append(row)
        print(row, flush=True)
        if row["val_px"] < best:
            best = row["val_px"]
            torch.save(net.state_dict(), out / f"{args.camera}.pt")
        epoch_s = time.time() - t
    with open(out / f"{args.camera}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"{args.camera}.json").write_text(
        json.dumps(dict(vars(args), device=dev, best_val_px=best, epochs=epoch), indent=1)
    )
    print(f"best val point error {best:.3f} px")


if __name__ == "__main__":
    main()
