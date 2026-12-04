"""Replay one sealed job of pass 2 (rng 2) up to a late-stop moment and record why the guard's gap was too far.

Usage: python diag_late_stop.py SEED T_FROM T_TO OUTDIR
Writes OUTDIR/diag_seedNN.json: per frame in [T_FROM, T_TO], the guard's measured gap and the truth split by part.
"""

import json
import sys
from pathlib import Path

HERE = Path("/Users/hassaan/Documents/dodao/robotics-lab-project/v3-safety-demo")
sys.path.insert(0, str(HERE))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import box_zone  # noqa: E402
import cameras  # noqa: E402
import hand  # noqa: E402
import run_guarded  # noqa: E402
import sensing  # noqa: E402
import ssm  # noqa: E402

seed, t_from, t_to, outdir = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
outdir.mkdir(parents=True, exist_ok=True)
run_guarded.OUT = outdir  # never touch results/
STATE = {}
ROWS = []


class Done(BaseException):  # not caught by the guard or the job
    pass


def shape_points(model, data, name):
    gid = model.geom(hand.PREFIX + name).id
    centre, rot, size = data.geom_xpos[gid], data.geom_xmat[gid].reshape(3, 3), model.geom_size[gid]
    pts = []
    if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * size
        pts.extend(centre + corners @ rot.T)
    else:
        r, half = size[0], size[1]
        for end in (-1, 1):
            axis_end = centre + rot[:, 2] * half * end
            pts.append(axis_end + rot[:, 2] * r * end)
            for side in (rot[:, 0], -rot[:, 0], rot[:, 1], -rot[:, 1]):
                pts.append(axis_end + side * r)
    return np.array(pts)


orig_capture = sensing.SafetyCamera.capture


def capture(self, model, data, number):
    STATE["model"], STATE["data"] = model, data
    return orig_capture(self, model, data, number)


sensing.SafetyCamera.capture = capture
orig_ssm = sensing.YoloDetector._detect_ssm


def detect_ssm(self, frame, boxes, confs):
    det = orig_ssm(self, frame, boxes, confs)
    t = frame.time
    if t > t_to:
        raise Done(f"reached {t_to}")
    if t < t_from:
        return det
    model, data = STATE["model"], STATE["data"]
    robot = frame.robot
    row = {"t": round(t, 3), "speed": frame.speed, "zone": det.zone, "guard gap": det.distance,
           "S": ssm.stop_distance(frame.speed), "boxes": [[round(v, 1) for v in b] for b in boxes]}
    parts = {}
    for name in hand.SHAPES:
        p = shape_points(model, data, name)
        parts[name] = {"gap": round(ssm.distance(p, robot), 4), "z min": round(float(p[:, 2].min()), 4),
                       "z max": round(float(p[:, 2].max()), 4)}
        px, front = cameras.to_pixels(model, data, cameras.SAFETY.name, p, cameras.SAFETY.width,
                                      cameras.SAFETY.height)
        inside = [any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes) for x, y in px]
        parts[name]["points in a box"] = f"{sum(inside)}/{len(inside)}"
    row["truth by part"] = parts
    row["truth skin gap"] = min(parts[n]["gap"] for n in hand.SKIN_SHAPES)
    row["truth sleeve gap"] = min(parts[n]["gap"] for n in hand.SLEEVE_SHAPES) if hand.SLEEVE_SHAPES else None
    per_box = []
    for b in boxes:
        h, w = frame.depth.shape
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        ys, xs = np.mgrid[y0:y1:box_zone.STRIDE, x0:x1:box_zone.STRIDE]
        pxs = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], axis=1)
        pos, rays = cameras.pixel_rays(self.cam_model, self.cam_data, cameras.SAFETY.name, pxs, w, h)
        allp = pos + frame.depth[ys.ravel(), xs.ravel()][:, None] * rays
        kept = allp[allp[:, 2] > box_zone.TABLE_SKIP]
        per_box.append({
            "pixels": len(allp), "kept (above TABLE_SKIP)": len(kept),
            "z of all box points (min, 5%, 50%, max)": [round(float(np.percentile(allp[:, 2], q)), 3)
                                                        for q in (0, 5, 50, 100)],
            "gap, kept points": round(ssm.distance(kept, robot), 4) if len(kept) else None,
            "gap, all points with z > -0.2": round(ssm.distance(allp[allp[:, 2] > -0.2], robot), 4),
        })
    row["boxes detail"] = per_box
    ROWS.append(row)
    return det


sensing.YoloDetector._detect_ssm = detect_ssm

(outdir / f"diag_seed{seed:02d}").mkdir(exist_ok=True)
try:
    out = run_guarded.job((seed, "person", "set", f"diag_seed{seed:02d}", "yolo", "v5", 2, "ssm", True, 120.0))
    end = out.get("error")
except Done as e:
    end = f"stopped: {e}"
(outdir / f"diag_seed{seed:02d}.json").write_text(json.dumps({"end": end, "rows": ROWS}, indent=1))
print(seed, "rows", len(ROWS), end)
