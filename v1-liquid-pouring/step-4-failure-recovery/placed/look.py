"""One look from the overhead camera: where each tube's top is, and where each rack is.

Step 0's own detector (YOLO11-seg, runs/yolo11s_640_800) and Step 0's own way of placing what it found
(detect_classify.locate: the top of the depth picture inside each outline), with one change:

**A pixel inside two tube outlines is used for neither.** Seen from above at an angle, a tall tube leans
across a short tube in the next cell, so the tall tube's pixels fall inside the short tube's outline too.
Step 0 takes the highest points of an outline as the tube's top, so it put the short tube at the tall one's
top and place. In 200 test scenes in v1's own layout this gave 14 false alarms; without the shared pixels, 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from carry.perceive import STEP0_WEIGHTS, overhead
from detect_classify.classes import CLASSES
from detect_classify.locate import locate, own_pixels


@dataclass
class Seen:
    tubes: list[np.ndarray] = field(default_factory=list)  # each (x, y, top), m
    racks: list[np.ndarray] = field(default_factory=list)  # each (x, y, top), m
    picture: np.ndarray | None = None  # the overhead colour picture
    outlines: list[np.ndarray] = field(default_factory=list)  # each tube's outline, for pictures
    calib: object = None  # the camera, to draw what was found on the picture


class Looker:
    def __init__(self, weights: Path = STEP0_WEIGHTS):
        from ultralytics import YOLO

        self.detector = YOLO(str(weights))

    def look(self, model: mujoco.MjModel, data: mujoco.MjData) -> Seen:
        rgb, depth, calib = overhead(model, data)
        result = self.detector.predict(rgb[..., ::-1].copy(), conf=0.25, retina_masks=True, verbose=False)[0]
        seen = Seen(picture=rgb, calib=calib)
        if result.masks is None:
            return seen
        masks = result.masks.data.cpu().numpy() > 0.5
        classes = [CLASSES[c] for c in result.boxes.cls.cpu().numpy().astype(int)]
        found = list(zip(classes, masks, strict=True))
        owns = own_pixels(found)
        tube_masks = [m for c, m in found if c == "test_tube"]
        shared = np.sum(tube_masks, axis=0) >= 2 if tube_masks else np.zeros(depth.shape, bool)
        for (cls, mask), own in zip(found, owns, strict=True):
            if cls == "test_tube":
                own = own & ~shared
            where = locate(cls, own, depth, calib)
            if where is None:
                continue
            point = np.array([where.x, where.y, where.top])
            if cls == "test_tube":
                seen.tubes.append(point)
                seen.outlines.append(mask)
            else:
                seen.racks.append(point)
        return seen
