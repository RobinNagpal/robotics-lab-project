"""The put-back check in the live run: one look from the overhead camera once both arms are back home.

before     the overhead camera's picture before the job (the scene as Step 0 saw it): every tube's top
run        where each tube should be (placed.check.places), one look now, and the rule (placed.check.judge)
picture    the overhead picture with the marks: a ring where each tube should be (green right, red wrong), a
           dot on each tube the camera found; cut square round the racks, for the run's video
"""

from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .check import HIGH, LOW, judge, places
from .look import Looker, Seen


class PutCheck:
    def __init__(self):
        self.looker = Looker()
        self.seen: Seen | None = None
        self.where = []
        self.result: dict = {}

    def before(self, seed: int, source: str, receiver: str):
        """The tubes before the job, and where the two the job picked stood."""
        from carry.episode import prepare
        from lab_scene import scene as lab

        model, _ = lab.build(seed)  # as putback.workflow.step0: the scene before anything moved
        data = mujoco.MjData(model)
        prepare(model, data)
        seen = self.looker.look(model, data)
        # Which two tubes the job picked: Step 1b remembers where it picked them. The saved runs kept only
        # their names, so they are matched by where they stood, as Step 3 does for the source
        # (putback.workflow.step0). This only says which tube is which; it is never used to judge.
        return seen.tubes, data.body(source).xpos[:2].copy(), data.body(receiver).xpos[:2].copy()

    def run(self, session) -> dict:
        s = session
        before, source_start, receiver_start = self.before(s.meta["seed"], s.source, s.receiver)
        self.where = places(before, source_start, receiver_start, getattr(s, "planned", {}))
        self.seen = self.looker.look(s.model, s.data)
        self.result = judge(self.where, self.seen.tubes)
        self.result["seen_tubes"] = [np.round(t * 1000, 1).tolist() for t in self.seen.tubes]
        return self.result

    def picture(self) -> np.ndarray:
        seen, calib = self.seen, self.seen.calib
        img = Image.fromarray(seen.picture)
        d = ImageDraw.Draw(img)
        points = []
        for p, row in zip(self.where, self.result["rows"], strict=True):
            if p.xy is None:
                continue
            u, v = calib.project(np.array([[*p.xy, p.top]]))[0]
            good = (
                row.get("seen")
                and row["off_mm"] <= row["allowed_mm"]
                and -LOW * 1000 <= row["height_mm"] <= HIGH * 1000
            )
            r = 16
            d.ellipse([u - r, v - r, u + r, v + r], outline=(0, 200, 0) if good else (230, 0, 0), width=4)
            points.append((u, v))
        for t in seen.tubes:
            u, v = calib.project(t[None])[0]
            d.ellipse([u - 5, v - 5, u + 5, v + 5], fill=(255, 220, 0))
            points.append((u, v))
        if not points:
            return np.asarray(img)
        pts = np.array(points)
        (u0, v0), (u1, v1) = pts.min(0), pts.max(0)
        side = max(u1 - u0, v1 - v0) + 160
        cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
        box = [int(cu - side / 2), int(cv - side / 2), int(cu + side / 2), int(cv + side / 2)]
        return np.asarray(img.crop(box))
