"""Quick checks of the pour-off's inverse kinematics and way. The whole pour-off (a pour, then rounds over the
waste beaker) takes a minute or two of wall time a scene, so it is tried by recovery/try_pour_off.py."""

import math
from pathlib import Path

import mujoco
import numpy as np

from recovery import pour_off, scene

STARTS = Path(__file__).resolve().parents[2] / "step-2-pour" / "data" / "starts"


def _tipper():
    model, data, containers, meta = scene.load(STARTS / "seed151_size150.npy")
    c = containers[meta["receiver"]]
    return model, data, pour_off.Tipper(model, data, meta["receiver"], c.height, c.radius)


def test_tipper_holds_where_it_is_and_tips_about_the_lip():
    model, data, tipper = _tipper()
    q0 = data.qpos[tipper.joints].copy()
    lip = tipper.lip(data)
    # Upright with the lip where it is: the arm's own pose.
    q, miss = tipper.solve(data, 0.0, lip, q0)
    assert miss < 1e-4
    assert np.abs(q - q0).max() < 0.01
    # Tipped 70 degrees towards the beaker, the lip kept where it was.
    q, miss = tipper.solve(data, 70.0, lip, q0, iterations=300)
    assert miss < 1e-3
    work = mujoco.MjData(model)
    work.qpos[:] = data.qpos
    work.qpos[tipper.joints] = q
    mujoco.mj_kinematics(model, work)
    pos, rot = tipper.grip
    site_R = work.site_xmat[tipper.mover.site].reshape(3, 3)
    tube_R = site_R @ rot.T
    bottom = work.site_xpos[tipper.mover.site] - tube_R @ pos
    lean = math.degrees(math.acos(tube_R[2, 2]))
    assert abs(lean - 70.0) < 2.5  # the receiver leaned about 1.4 degrees in the fingers to start with
    assert np.linalg.norm(bottom + tube_R @ tipper.lip_local - lip) < 0.002
    # The top went towards the beaker.
    to_waste = np.array(scene.WASTE_XY) - data.body(tipper.receiver).xpos[:2]
    assert tube_R[:2, 2] @ to_waste > 0


def test_way_points_go_down_aside_then_level_with_the_beaker():
    lip = np.array([0.46, 0.0, 0.35])
    place = np.array([0.65, 0.12, 0.17])
    points = pour_off.way_points(lip, place, 0.07, -0.06, 0.25)
    assert np.allclose(points[1], [0.46, 0.0, 0.28])
    assert np.allclose(points[2], [0.46, -0.06, 0.28])
    assert np.allclose(points[3], [0.65, -0.06, 0.25])
