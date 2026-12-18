"""The two cameras that watch the lip, and the maths from their pictures to the lip's place.

    pour camera   Step 2's camera (lab_scene POUR_CAMERA): level with the receiver, 1.2 m away
    lip camera    new (recovery.scene.LIP_CAMERA): across the table from it, 30 degrees down, 1.05 m away

Each camera's watcher picture is a fixed 128 x 128 window round the place where the lip should be (AIM):
the pour camera's window at full size, the lip camera's a 256 x 256 window shrunk by half. Both come out at
about 0.6 mm per pixel. The cameras never move, and the receiver is always held at the same place (within
about 2 mm, both sizes), so the windows are fixed: no truth from the simulator is needed to place them.

A point found in both pictures (the lip, or the centre of the receiver's opening) is a line of sight from
each camera; the point is where the two lines come closest (``triangulate``). Its place in the world, in m.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from lab_scene.settings import IMAGE_SIZE, POUR_CAMERA
from PIL import Image
from pour.tilt import LIP_OUT, LIP_UP

from recovery import scene

CROP = 128  # pixels, each side of a watcher picture
AIM = np.array(scene.LIP_CAMERA_AIM)  # both windows are centred on this point
# The lip's planned place from the centre of the receiver's opening (pour.tilt LIP_OUT, LIP_UP): 15 mm
# towards the source (along the pour, +x) and 20 mm above it.
PLANNED = np.array([LIP_OUT, 0.0, LIP_UP])


def _axes(xyaxes) -> np.ndarray:
    """A camera's rotation (columns: its picture's right, its up, and backwards), as MuJoCo makes it."""
    x = np.asarray(xyaxes[:3], float)
    x /= np.linalg.norm(x)
    y = np.asarray(xyaxes[3:], float)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


@dataclass
class View:
    name: str  # the MuJoCo camera's name
    pos: np.ndarray
    R: np.ndarray
    fovy: float  # degrees
    shrink: int  # the window is CROP * shrink pixels of the full picture, shrunk to CROP

    def __post_init__(self) -> None:
        self.W, self.H = IMAGE_SIZE
        self.f = (self.H / 2) / math.tan(math.radians(self.fovy) / 2)
        u, v = self.full_px(AIM)
        side = CROP * self.shrink
        self.x0 = int(np.clip(round(u - side / 2), 0, self.W - side))
        self.y0 = int(np.clip(round(v - side / 2), 0, self.H - side))

    def full_px(self, p: np.ndarray) -> np.ndarray:
        """Pixel (column, row) of a world point in the full 640 x 480 picture."""
        c = self.R.T @ (np.asarray(p, float) - self.pos)
        return np.array([self.W / 2 + self.f * c[0] / -c[2], self.H / 2 - self.f * c[1] / -c[2]])

    def px(self, p: np.ndarray) -> np.ndarray:
        """Pixel (column, row) of a world point in the watcher picture."""
        return (self.full_px(p) - (self.x0, self.y0)) / self.shrink

    def crop(self, image: np.ndarray) -> np.ndarray:
        side = CROP * self.shrink
        out = image[self.y0 : self.y0 + side, self.x0 : self.x0 + side]
        if self.shrink > 1:  # each new pixel the mean of shrink x shrink old ones
            out = np.asarray(Image.fromarray(out).reduce(self.shrink))
        return np.ascontiguousarray(out)

    def ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The line of sight through a watcher-picture pixel: the camera's place and a unit direction."""
        u, v = np.asarray(uv, float) * self.shrink + (self.x0, self.y0)
        d = self.R @ np.array([(u - self.W / 2) / self.f, -(v - self.H / 2) / self.f, -1.0])
        return self.pos, d / np.linalg.norm(d)


def views() -> dict[str, View]:
    pos, xyaxes = scene.lip_camera_pose()
    return {
        "pour": View(
            "pour", np.array(POUR_CAMERA.pos, float), _axes(POUR_CAMERA.xyaxes), POUR_CAMERA.fovy, 1
        ),
        "lip": View(scene.LIP_CAMERA, pos, _axes(xyaxes), scene.LIP_CAMERA_FOVY, 2),
    }


def triangulate(rays: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """The point nearest to all the lines (least squares): where two lines of sight meet."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)  # takes away the part along the line
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def locate(points: dict[str, np.ndarray], vs: dict[str, View]) -> np.ndarray:
    """World place of one point from its pixel in each watcher picture: {"pour": (u, v), "lip": (u, v)}."""
    return triangulate([vs[k].ray(uv) for k, uv in points.items()])


def offset(lip: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """The lip's place from the centre of the receiver's opening, minus the planned one (m): along the
    pour (x), sideways (y) and height (z). Zero is a lip exactly where it should be."""
    return np.asarray(lip) - np.asarray(rim) - PLANNED
