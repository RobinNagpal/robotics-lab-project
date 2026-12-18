"""The rule to compare the lip network with: template matching, no learning.

For each camera and each point (the lip, the centre of the opening), a small template picture of how that
point looks: the mean of the 24 x 24 patch round the true point in the training pictures. In a new picture
the rule slides each template over the whole picture and takes the place where it matches best (normalised
cross-correlation, the usual way to find a known pattern), then fits a curve through the best score and its
neighbours to place the point between pixels. Nothing is trained: the templates are just averages.
"""

from __future__ import annotations

import cv2
import numpy as np

HALF = 12  # the template is 2 * HALF pixels each side


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def templates(images: np.ndarray, points: np.ndarray) -> list[np.ndarray]:
    """One template per point: the mean patch round it over the pictures given."""
    out = []
    for k in range(points.shape[1]):
        patches = []
        for img, p in zip(images, points[:, k], strict=True):
            u, v = np.round(p).astype(int)
            g = _gray(img)
            if HALF <= u <= g.shape[1] - HALF and HALF <= v <= g.shape[0] - HALF:
                patches.append(g[v - HALF : v + HALF, u - HALF : u + HALF])
        out.append(np.mean(patches, axis=0).astype(np.float32))
    return out


def find(img: np.ndarray, tmpls: list[np.ndarray]) -> np.ndarray:
    """The points (2, 2) in pixels where the templates match best."""
    g = _gray(img)
    pts = []
    for t in tmpls:
        score = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        _, _, _, (x, y) = cv2.minMaxLoc(score)
        dx = _peak(score[y, max(x - 1, 0) : x + 2]) if 0 < x < score.shape[1] - 1 else 0.0
        dy = _peak(score[max(y - 1, 0) : y + 2, x]) if 0 < y < score.shape[0] - 1 else 0.0
        pts.append((x + dx + HALF, y + dy + HALF))  # the template's centre, in pixel coordinates
    return np.array(pts, np.float32)


def _peak(s: np.ndarray) -> float:
    """Where a curve through three scores tops out, from the middle one (-0.5 to 0.5)."""
    a, b, c = s
    den = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0
