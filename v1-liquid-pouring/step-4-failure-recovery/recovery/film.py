"""A quick, low-quality video of one run, to check by eye that each failure is noticed and fixed.

Each frame: a view of the table from the front (640 x 360), the pour camera's strip of the receiver on
the right, and below them what the boss knows and the last rules it used. Frames go straight to ffmpeg.
Nothing here changes what the robots see: this renderer is separate from their cameras.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 640, 360
STRIP_W = 90
PANEL = 150
TRAY_W = 160  # the tray camera's picture, in the panel below the status line (Phase 2)
LIP_W = 120  # the lip camera's picture, next to it (Phase 2)
FPS = 15
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def _font(size: int):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


class Film:
    def __init__(self, model: mujoco.MjModel, path: Path, title: str):
        self.renderer = mujoco.Renderer(model, H, W)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        # From behind Arm B's side, a little above: both grippers and the tubes, the tray, the waste
        # beaker and the check rack are all in view.
        self.camera.lookat[:] = (0.48, 0.03, 0.24)
        self.camera.distance = 0.85
        self.camera.azimuth = 120.0
        self.camera.elevation = -25.0
        self.title = title
        self.size = (W + STRIP_W + 6, H + PANEL)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        cmd += ["-s", f"{self.size[0]}x{self.size[1]}", "-r", str(FPS), "-i", "-"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p", str(path)]
        self.ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.big, self.small = _font(17), _font(14)
        self.frames = 0

    def frame(
        self,
        data: mujoco.MjData,
        strip: np.ndarray | None,
        status: str,
        lines: list[str],
        alert: str,
        tray: np.ndarray | None = None,
        lip: np.ndarray | None = None,
    ):
        self.renderer._gl_context.make_current()
        self.renderer.update_scene(data, camera=self.camera)
        view = self.renderer.render()
        img = Image.new("RGB", self.size, (20, 22, 28))
        img.paste(Image.fromarray(view), (0, 0))
        if strip is not None:
            s = Image.fromarray(strip).resize((STRIP_W, H))
            img.paste(s, (W + 6, 0))
        if tray is not None:  # Phase 2: what the tray camera sees, bottom right
            t = Image.fromarray(tray).resize((TRAY_W, TRAY_W * tray.shape[0] // tray.shape[1]))
            img.paste(t, (self.size[0] - TRAY_W, self.size[1] - t.height))
        if lip is not None:  # Phase 2: the lip camera's picture with the network's marks, left of the tray's
            s = Image.fromarray(lip).resize((LIP_W, LIP_W))
            img.paste(s, (self.size[0] - TRAY_W - LIP_W - 6, self.size[1] - LIP_W))
        d = ImageDraw.Draw(img)
        d.text((8, 6), self.title, font=self.big, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        if alert:
            d.text((8, 30), alert, font=self.big, fill=(255, 90, 80), stroke_width=2, stroke_fill=(0, 0, 0))
        y = H + 6
        d.text((8, y), status, font=self.big, fill=(230, 230, 120))
        width = 84 if lip is None else 60  # leave room for the pictures on the right
        for line in lines[-6:]:
            y += 22
            d.text((8, y), line[:width], font=self.small, fill=(220, 220, 220))
        self.ffmpeg.stdin.write(np.asarray(img).tobytes())
        self.frames += 1

    def close(self) -> None:
        self.ffmpeg.stdin.close()
        self.ffmpeg.wait()
        self.renderer.close()
