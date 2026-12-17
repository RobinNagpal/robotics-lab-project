"""The lip watcher in the live pour: both cameras' pictures, marked by the trained networks.

read         every call (every 0.1 s while the source is over the receiver): the pour camera's picture
             (the one the pour already took) and a new picture from the lip camera; each network marks the
             lip and the centre of the opening; the two cameras give their places (lip.geometry); the
             reading is the lip's offset from its planned place (m: along the pour, sideways, height)
latest       the newest reading's distance from the planned place, along and sideways (m): the alarm (R10)
             uses it, so it comes as soon as the truth would. A wrong picture can only cost a short stop: the
             boss then measures again with the arm still (``offset``) before it decides anything.
offset       the middle of the last 3 readings: the measurement with the arm still, and the video.
             ``ready`` once there are 3 since the last ``reset``.
reset        forget the readings: after the lip has been moved on purpose (lining up again)
rim          where the centre of the opening is, from the last reading (the pour camera's strip follows it)
picture      the lip camera's watcher picture with the network's marks, for the video
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from recovery import scene

from .geometry import locate, offset, views
from .net import LipNet, soft_argmax

WEIGHTS = Path(__file__).resolve().parents[1] / "runs" / "lip" / "first"
SMOOTH = 3  # readings


class LipWatch:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, weights: Path = WEIGHTS):
        self.views = views()
        self.nets = {}
        for cam in self.views:
            f = weights / f"{cam}.pt"
            if not f.exists():  # trained weights are not kept in git
                raise FileNotFoundError(f"{f} is missing: run `make lip-data lip-train` first (about 21 min)")
            net = LipNet()
            net.load_state_dict(torch.load(f, map_location="cpu"))
            net.eval()
            self.nets[cam] = net
        self.renderer = mujoco.Renderer(model, self.views["lip"].H, self.views["lip"].W)
        self.readings: list[np.ndarray] = []
        self.lip: np.ndarray | None = None
        self.rim: np.ndarray | None = None
        self.picture: np.ndarray | None = None

    def read(self, data: mujoco.MjData, pour_picture: np.ndarray) -> np.ndarray:
        self.renderer._gl_context.make_current()
        self.renderer.update_scene(data, camera=scene.LIP_CAMERA)
        crops = {
            "pour": self.views["pour"].crop(pour_picture),
            "lip": self.views["lip"].crop(self.renderer.render()),
        }
        pts = {}
        with torch.no_grad():
            for cam, crop in crops.items():
                x = torch.from_numpy(np.array(crop)).permute(2, 0, 1).float()[None] / 255.0
                pts[cam] = soft_argmax(self.nets[cam](x))[0][0].numpy()  # (2 points, 2)
        self.lip = locate({c: p[0] for c, p in pts.items()}, self.views)
        self.rim = locate({c: p[1] for c, p in pts.items()}, self.views)
        reading = offset(self.lip, self.rim)
        self.readings.append(reading)
        self.picture = _marked(crops["lip"], pts["lip"])
        return reading

    @property
    def ready(self) -> bool:
        return len(self.readings) >= SMOOTH

    @property
    def offset(self) -> np.ndarray:
        return np.median(np.array(self.readings[-SMOOTH:]), axis=0)

    @property
    def latest(self) -> float:
        return float(np.linalg.norm(self.readings[-1][:2])) if self.readings else 0.0

    @property
    def flat(self) -> float:
        """How far the lip is from its planned place, along the pour and sideways together (m)."""
        return float(np.linalg.norm(self.offset[:2]))

    def reset(self) -> None:
        self.readings = []

    def close(self) -> None:
        self.renderer.close()


def _marked(crop: np.ndarray, pts: np.ndarray) -> np.ndarray:
    img = Image.fromarray(crop)
    d = ImageDraw.Draw(img)
    for (u, v), colour in zip(pts, ((255, 60, 60), (60, 255, 60)), strict=True):
        d.line([u - 4, v, u + 4, v], fill=colour, width=1)
        d.line([u, v - 4, u, v + 4], fill=colour, width=1)
    return np.asarray(img)
