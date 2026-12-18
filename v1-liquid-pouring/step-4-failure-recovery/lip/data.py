"""The lip watcher's pictures and labels (lip.record), ready for training: one camera at a time.

Each example is one watcher picture (128 x 128, lip.geometry) and two points in it, in pixels:

    0  the lip: the point of the source's opening nearest the receiver, where the balls leave
    1  the centre of the receiver's opening

The points come from the simulator's true places, put into the picture with the camera's own maths
(lip.geometry), so they are exact. Each point is also given as a target "heat map" (a small blob where it
is) on a grid half the picture's size (64 x 64): the network learns to draw these maps.

A few recorded pours went wrong near their end (4 of 60): the receiver was knocked in Arm A's fingers, or the
lip ended up far off its place. A pour's pictures are kept up to the first one
where the receiver has dropped (its opening 3 mm lower than at the start) or the lip is more than 12 mm off
in any direction (more than the recording ever moves it): from then on nothing is held where it should be.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import offset, views

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "lip"
KEEP_OFF = 0.012  # m: past this, a pour has gone wrong (see above)
KEEP_DROP = 0.003  # m
STRIDE = 2  # the heat maps are this much smaller than the picture
SIGMA = 1.0  # cells: the blob's spread
SHIFT = 4  # pixels: training pictures are moved up to this far, points with them


def load(split: str) -> dict:
    """Every recorded pour of a split, joined: pictures of both cameras, true places, and which pour."""
    files = sorted((DATA / split).glob("*.npz"))
    parts = {k: [] for k in ("pour", "lip", "lip3d", "rim3d", "tilt", "time", "in_front", "pour_no")}
    meta = []
    for k, f in enumerate(files):
        z = np.load(f)
        n = kept(z)
        for key in parts:
            if key != "pour_no":
                parts[key].append(z[key][:n])
        parts["pour_no"].append(np.full(n, k))
        meta.append(json.loads(f.with_suffix(".json").read_text()))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["meta"] = meta
    return out


def kept(z) -> int:
    """How many of a pour's pictures to keep: those before it went wrong."""
    off = np.array([offset(lip, rim) for lip, rim in zip(z["lip3d"], z["rim3d"], strict=True)])
    bad = (np.abs(off).max(axis=1) > KEEP_OFF) | (z["rim3d"][:, 2] < z["rim3d"][0, 2] - KEEP_DROP)
    return int(np.argmax(bad)) if bad.any() else len(bad)


def points(data: dict, camera: str) -> np.ndarray:
    """(n, 2 points, 2) pixel places of the lip and the opening's centre in one camera's pictures."""
    v = views()[camera]
    return np.stack(
        [np.stack([v.px(lip), v.px(rim)]) for lip, rim in zip(data["lip3d"], data["rim3d"], strict=True)]
    ).astype(np.float32)


class LipPictures(Dataset):
    def __init__(self, split: str, camera: str, jitter: bool = False, data: dict | None = None):
        d = data if data is not None else load(split)
        self.images = d[camera]
        self.points = points(d, camera)
        self.jitter = jitter
        self.rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img, pts = self.images[i], self.points[i].copy()
        if self.jitter:
            dx, dy = self.rng.integers(-SHIFT, SHIFT + 1, size=2)
            img = _shift(img, dx, dy)
            pts += (dx, dy)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        if self.jitter:  # a little brighter or darker, as lighting would change
            x = (x * self.rng.uniform(0.85, 1.15) + self.rng.uniform(-0.05, 0.05)).clamp(0, 1)
        return x, torch.from_numpy(pts)


def _shift(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """The picture moved dx right and dy down; the uncovered edge repeats the old edge."""
    h, w = img.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return img[ys][:, xs]


def heat_maps(pts: torch.Tensor, size: int) -> torch.Tensor:
    """Target maps (batch, points, size, size) for pixel points (batch, points, 2), each summing to 1."""
    cells = (pts - STRIDE / 2) / STRIDE  # a cell's centre is at pixel STRIDE * j + STRIDE / 2
    j = torch.arange(size, dtype=pts.dtype, device=pts.device)
    gx = torch.exp(-((j[None, None, :] - cells[..., 0:1]) ** 2) / (2 * SIGMA**2))
    gy = torch.exp(-((j[None, None, :] - cells[..., 1:2]) ** 2) / (2 * SIGMA**2))
    maps = gy[..., :, None] * gx[..., None, :]
    return maps / maps.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
