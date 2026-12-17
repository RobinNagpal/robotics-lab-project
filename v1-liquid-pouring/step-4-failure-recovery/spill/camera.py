"""The tray camera's picture, as the spill watcher sees it.

The camera and the tray never move, so the tray is always in the same place in the picture. The watcher
looks only at a box round the tray, shrunk by half, and everything outside the tray's outline is blacked out
(a ball on the table next to the tray is not in the tray).

    picture   640 x 480, from the camera "tray" (recovery.scene.TRAY_CAMERA)
    crop      the box round the tray's outline, plus a few pixels, shrunk by SHRINK
    mask      inside the tray's outline (its walls' outer edge, from the floor to the top)
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from lab_scene.settings import IMAGE_SIZE
from PIL import Image, ImageDraw

from recovery import scene

SHRINK = 2
MARGIN = 6  # pixels round the tray's outline, before shrinking


class TrayCamera:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.cam = model.camera(scene.TRAY_CAMERA).id
        self.width, self.height = IMAGE_SIZE
        self.renderer = mujoco.Renderer(model, self.height, self.width)
        mujoco.mj_forward(model, data)
        hx, hy = scene.TRAY_HALF
        t = scene.TRAY_WALL
        cx, cy = scene.TRAY_CENTRE
        corners = [
            (cx + sx * (hx + t), cy + sy * (hy + t), z)
            for sx in (-1, 1)
            for sy in (-1, 1)
            for z in (0.0, scene.TRAY_HEIGHT)
        ]
        uv = np.array([self.project(data, np.array(c)) for c in corners])
        hull = _hull(uv)
        x0, y0 = np.floor(uv.min(0)).astype(int) - MARGIN
        x1, y1 = np.ceil(uv.max(0)).astype(int) + MARGIN
        # a size that halves evenly
        x1 += (x1 - x0) % SHRINK
        y1 += (y1 - y0) % SHRINK
        self.box = (max(0, x0), max(0, y0), min(self.width, x1), min(self.height, y1))
        mask = Image.new("L", (self.width, self.height), 0)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in hull], fill=255)
        bx0, by0, bx1, by1 = self.box
        self.mask_full = np.asarray(mask)[by0:by1, bx0:bx1] > 0
        small = mask.crop(self.box).resize(((bx1 - bx0) // SHRINK, (by1 - by0) // SHRINK), Image.BILINEAR)
        self.mask = np.asarray(small) > 127
        self.shape = self.mask.shape  # (height, width) of the watcher's picture

    def project(self, data: mujoco.MjData, p: np.ndarray) -> tuple[float, float]:
        """Pixel (column, row) of a point in the full picture."""
        pos = data.cam_xpos[self.cam]
        R = data.cam_xmat[self.cam].reshape(3, 3)
        c = R.T @ (np.asarray(p) - pos)  # camera frame: x right, y up, looking along -z
        f = (self.height / 2) / math.tan(math.radians(self.model.cam_fovy[self.cam]) / 2)
        return self.width / 2 + f * c[0] / -c[2], self.height / 2 - f * c[1] / -c[2]

    def _current(self) -> None:
        """Other renderers (the pour camera, the video) share the process: draw with this one's context."""
        ctx = getattr(self.renderer, "_gl_context", None)
        if ctx is not None:
            ctx.make_current()

    def full(self, data: mujoco.MjData) -> np.ndarray:
        self._current()
        self.renderer.update_scene(data, camera=self.cam)
        return self.renderer.render()

    def crop(self, image: np.ndarray) -> np.ndarray:
        """The watcher's picture: the box round the tray, shrunk, black outside the tray."""
        bx0, by0, bx1, by1 = self.box
        small = Image.fromarray(image[by0:by1, bx0:bx1]).resize(
            (self.shape[1], self.shape[0]), Image.BILINEAR
        )
        out = np.asarray(small).copy()
        out[~self.mask] = 0
        return out

    def segment(self, data: mujoco.MjData) -> np.ndarray:
        """Which geom each pixel of the full picture shows (-1: none)."""
        self._current()
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(data, camera=self.cam)
        seg = self.renderer.render()[..., 0].copy()
        self.renderer.disable_segmentation_rendering()
        return seg

    def to_crop(self, uv: np.ndarray) -> np.ndarray:
        """Full-picture pixels to the watcher's picture's pixels."""
        bx0, by0, _, _ = self.box
        return (np.asarray(uv) - (bx0, by0)) / SHRINK

    def close(self) -> None:
        self.renderer.close()


def _hull(points: np.ndarray) -> np.ndarray:
    """The convex hull of 2-D points, in order round it."""
    pts = sorted(map(tuple, points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])
