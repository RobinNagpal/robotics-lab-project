"""Score the lip network and the template rule on the test pours (lip.record, seeds 150 to 159).

For both, per camera: how far each point is from the true one (pixels). Then both cameras together: the
lip's place from the centre of the opening, minus the planned place (lip.geometry.offset), against the true
one, in mm, for each direction (along the pour, sideways, height). Last, the decision the boss makes from it
(rule R10: the lip more than 3.5 mm off its planned place, along and sideways together), from the middle of
the last 3 readings, as the live watcher will do,
and from each picture alone. In this dataset pictures are 0.2 s apart and the lip is moved at 2 cm/s, so the
middle of the last 3 lags behind a moving lip by up to 4 mm: that measures the lag, not the network.

    python -m lip.evaluate --name first [--figure ../docs/.../images/test-marks.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import rule
from .data import LipPictures, load, points
from .geometry import locate, offset, views
from .net import POINTS, LipNet
from .train import OUT, device, predict

LIMIT = 0.0035  # m: R10's limit (recovery.session.LIP_LIMIT)
CAMERAS = ("pour", "lip")
AXES = ("along", "sideways", "height")


def offsets(pts: dict[str, np.ndarray]) -> np.ndarray:
    """(n, 3) lip offsets in m from the points (n, 2, 2) found in each camera's pictures."""
    vs = views()
    out = []
    for i in range(len(pts["pour"])):
        lip = locate({c: pts[c][i, 0] for c in CAMERAS}, vs)
        rim = locate({c: pts[c][i, 1] for c in CAMERAS}, vs)
        out.append(offset(lip, rim))
    return np.array(out)


def smoothed(values: np.ndarray, pour_no: np.ndarray) -> np.ndarray:
    """The middle of the last 3 readings of the same pour (fewer at a pour's start)."""
    out = np.empty_like(values)
    for i in range(len(values)):
        lo = i
        while lo > 0 and i - lo < 2 and pour_no[lo - 1] == pour_no[i]:
            lo -= 1
        out[i] = np.median(values[lo : i + 1], axis=0)
    return out


def score(name: str, found: dict[str, np.ndarray], true_pts: dict, truth: np.ndarray, data: dict) -> dict:
    res = {"method": name, "pixels": {}}
    for c in CAMERAS:
        err = np.linalg.norm(found[c] - true_pts[c], axis=-1)
        res["pixels"][c] = {
            p: {
                "mean": round(float(err[:, k].mean()), 2),
                "95%": round(float(np.percentile(err[:, k], 95)), 2),
                "worst": round(float(err[:, k].max()), 1),
            }
            for k, p in enumerate(POINTS)
        }
    est = offsets(found)
    err = np.abs(est - truth) * 1000
    res["mm"] = {
        a: {
            "mean": round(float(err[:, k].mean()), 2),
            "95%": round(float(np.percentile(err[:, k], 95)), 2),
            "worst": round(float(err[:, k].max()), 1),
        }
        for k, a in enumerate(AXES)
    }
    est_s = smoothed(est, data["pour_no"])
    err_s = np.abs(est_s - truth) * 1000
    res["mm_smoothed"] = {
        a: {
            "mean": round(float(err_s[:, k].mean()), 2),
            "95%": round(float(np.percentile(err_s[:, k], 95)), 2),
        }
        for k, a in enumerate(AXES)
    }
    flat_true = np.linalg.norm(truth[:, :2], axis=1)
    alarm_true = flat_true > LIMIT
    clear = np.abs(flat_true - LIMIT) > 0.001  # more than 1 mm from the limit either way
    for key, e in (("R10, each picture", est), ("R10, middle of the last 3 (0.4 s here)", est_s)):
        alarm_est = np.linalg.norm(e[:, :2], axis=1) > LIMIT
        res[key] = {
            "pictures": int(len(truth)),
            "right": round(float((alarm_true == alarm_est).mean()), 3),
            "missed (lip off, no alarm)": int((alarm_true & ~alarm_est).sum()),
            "false alarms": int((~alarm_true & alarm_est).sum()),
            "right, leaving out the 1 mm either side of the limit": round(
                float((alarm_true == alarm_est)[clear].mean()), 3
            ),
        }
    ball = data["in_front"][:, 0, 0]  # a ball in front of the lip in the pour camera
    if ball.any():
        res["pour camera lip error, ball in front (px)"] = round(
            float(np.linalg.norm(found["pour"][ball, 0] - true_pts["pour"][ball, 0], axis=-1).mean()), 2
        )
    res["_est"] = est_s
    return res


def figure(path: Path, data: dict, found: dict, true_pts: dict, picks: list[int]) -> None:
    from PIL import Image, ImageDraw

    S = 2
    tiles = Image.new("RGB", (len(picks) * 128 * S, 2 * 128 * S), "white")
    for col, i in enumerate(picks):
        for row, c in enumerate(CAMERAS):
            im = Image.fromarray(data[c][i]).resize((128 * S, 128 * S), Image.NEAREST)
            dr = ImageDraw.Draw(im)
            for k, colour in enumerate(("red", "lime")):
                u, v = true_pts[c][i, k] * S
                dr.ellipse([u - 6, v - 6, u + 6, v + 6], outline="white", width=1)
                u, v = found[c][i, k] * S
                dr.line([u - 5, v, u + 5, v], fill=colour, width=2)
                dr.line([u, v - 5, u, v + 5], fill=colour, width=2)
            tiles.paste(im, (col * 128 * S, row * 128 * S))
    path.parent.mkdir(parents=True, exist_ok=True)
    tiles.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", default="first")
    parser.add_argument("--figure", type=Path, help="save a picture of the network's marks on test pictures")
    args = parser.parse_args()
    dev = device()
    train, test = load("train"), load("test")
    truth = np.array([offset(lp, rm) for lp, rm in zip(test["lip3d"], test["rim3d"], strict=True)])
    true_pts = {c: points(test, c) for c in CAMERAS}
    net_pts, rule_pts = {}, {}
    for c in CAMERAS:
        net = LipNet().to(dev)
        net.load_state_dict(torch.load(OUT / args.name / f"{c}.pt", map_location=dev))
        net_pts[c] = predict(net, LipPictures("test", c, data=test), dev)
        tm = rule.templates(train[c], points(train, c))
        rule_pts[c] = np.stack([rule.find(img, tm) for img in test[c]])
    results = [
        score("network", net_pts, true_pts, truth, test),
        score("template rule", rule_pts, true_pts, truth, test),
    ]
    flat = np.linalg.norm(truth[:, :2], axis=1) * 1000
    summary = {
        "test pours": len(test["meta"]),
        "pictures": len(truth),
        "true offsets (mm): along, sideways, height, min/max": [
            truth.min(0).round(4).tolist(),
            truth.max(0).round(4).tolist(),
        ],
        "pictures with the lip over 3.5 mm off (flat)": int((flat > 3.5).sum()),
        "ball in front of the lip, pour camera / lip camera": test["in_front"][:, :, 0]
        .mean(0)
        .round(3)
        .tolist(),
        "arm in front of the lip, pour camera / lip camera": test["in_front"][:, :, 1]
        .mean(0)
        .round(3)
        .tolist(),
    }
    for r in results:
        r.pop("_est")
    out = OUT / args.name / "test.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary, indent=1))
    for r in results:
        print(json.dumps(r, indent=1))
    if args.figure:
        rng = np.random.default_rng(3)
        picks = sorted(rng.choice(len(truth), size=4, replace=False).tolist())
        figure(args.figure, test, net_pts, true_pts, picks)
        print("figure:", args.figure)


if __name__ == "__main__":
    main()
