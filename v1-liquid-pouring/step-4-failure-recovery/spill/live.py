"""The spill watcher in the live pour: the tray camera's picture, counted by the trained network.

reading      every call: the network's count of the balls in the tray now, and the boss's reading: the
             middle of the last 3 counts, rounded (as tested in spill.evaluate)
before       the reading before the pour began: balls already in the tray from an earlier spill
new          reading - before: the balls this pour has spilled. The boss judges these.
"""

from __future__ import annotations

import statistics
from pathlib import Path

import mujoco
import torch

from .camera import TrayCamera
from .net import SpillNet, count

WEIGHTS = Path(__file__).resolve().parents[1] / "runs" / "spill" / "first" / "best.pt"


class SpillWatch:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, weights: Path = WEIGHTS):
        if not weights.exists():  # trained weights are not kept in git
            raise FileNotFoundError(f"{weights} is missing: run `make spill-data spill-train` first (about 25 min)")
        self.camera = TrayCamera(model, data)
        self.net = SpillNet()
        self.net.load_state_dict(torch.load(weights, map_location="cpu"))
        self.net.eval()
        self.counts: list[float] = []
        self.picture = None
        self.reading = 0
        for _ in range(3):  # the tray before the pour: three looks, the middle one
            self.read(data)
        self.before = self.reading

    def read(self, data: mujoco.MjData) -> int:
        self.picture = self.camera.crop(self.camera.full(data))
        x = torch.from_numpy(self.picture).permute(2, 0, 1).float()[None] / 255.0
        with torch.no_grad():
            self.counts.append(float(count(self.net(x))[0]))
        self.reading = round(statistics.median(self.counts[-3:]))
        return self.reading

    @property
    def new(self) -> int:
        return max(0, self.reading - self.before)
