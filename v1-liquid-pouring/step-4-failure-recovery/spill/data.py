"""The spill watcher's pictures and labels (spill.record), ready for training.

Each example is one tray picture (240 x 320, black outside the tray) and two labels:

    count   the true number of balls lying in the tray
    dots    a "dot map" a quarter of the picture's size: one small blob per ball, where the ball is, each
            blob adding up to 1. The network learns to draw this map; its count is the map's sum. So it
            counts balls one by one, and a tray with 7 balls is no harder than one with 3, even if it saw
            few pictures with exactly 7.

Balls the camera cannot see (behind a tube, under another ball) still get a dot and count: the boss needs
the true number, so the network is asked for it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "spill"
DOWN = 4  # the dot map is this much smaller than the picture
SIGMA = 1.0  # cells: the blob's spread on the dot map


class Pours(Dataset):
    def __init__(self, split: str, jitter: bool = False):
        self.files = sorted((DATA / split).glob("*.npz"))
        images, counts, visible, dots, pour, time = [], [], [], [], [], []
        self.meta = []
        for k, f in enumerate(self.files):
            z = np.load(f)
            n = len(z["count"])
            images.append(z["images"])
            counts.append(z["count"])
            visible.append(z["visible"])
            time.append(z["time"])
            pour.append(np.full(n, k))
            pts, frame = z["points"], z["points_frame"]
            dots += [pts[frame == i] for i in range(n)]
            self.meta.append(json.loads(f.with_suffix(".json").read_text()))
        self.images = np.concatenate(images)
        self.count = np.concatenate(counts).astype(np.float32)
        self.visible = np.concatenate(visible).astype(np.float32)
        self.time = np.concatenate(time)
        self.pour = np.concatenate(pour)
        self.points = dots
        self.jitter = jitter
        h, w = self.images.shape[1:3]
        self.map_shape = (h // DOWN, w // DOWN)
        self.rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.images)

    def dot_map(self, i: int) -> np.ndarray:
        H, W = self.map_shape
        out = np.zeros((H, W), np.float32)
        ys, xs = np.mgrid[0:H, 0:W]
        for u, v in self.points[i]:
            cx, cy = u / DOWN - 0.5, v / DOWN - 0.5
            g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * SIGMA**2))
            if g.sum() > 0:
                out += g / g.sum()
        return out

    def __getitem__(self, i: int):
        x = torch.from_numpy(self.images[i]).permute(2, 0, 1).float() / 255.0
        if self.jitter:  # a little brighter or darker, as lighting would change
            x = (x * self.rng.uniform(0.85, 1.15) + self.rng.uniform(-0.05, 0.05)).clamp(0, 1)
        return x, torch.from_numpy(self.dot_map(i))[None], torch.tensor(self.count[i])
