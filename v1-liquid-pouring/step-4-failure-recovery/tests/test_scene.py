"""The recovery parts: saved starts still load, and the ball counters see a ball where it was put."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
from lab_scene import liquid
from lab_scene import scene as lab
from lab_scene.racks import slot_positions
from pour import start

from recovery import scene
from recovery.scene import TRAY_CENTRE, WASTE_XY

START = Path(__file__).resolve().parents[2] / "step-2-pour" / "data" / "starts" / "seed150_size200.npy"


@pytest.fixture(scope="module")
def plain_and_extras():
    return lab.build(150)[0], scene.build(150)[0]


def test_the_parts_add_no_state(plain_and_extras):
    plain, extras = plain_and_extras
    assert (extras.nbody, extras.nq, extras.nv) == (plain.nbody, plain.nq, plain.nv)
    assert mujoco.mj_stateSize(extras, start.STATE) == mujoco.mj_stateSize(plain, start.STATE)
    parts = scene.part_geoms(extras)
    assert all(mask.any() for mask in parts.values())
    assert all((extras.geom_bodyid[mask] == 0).all() for mask in parts.values())


@pytest.mark.skipif(not START.exists(), reason="no saved Step 1b runs")
def test_a_saved_start_loads_and_nothing_touches_the_parts():
    model, data, containers, meta = scene.load(START)
    assert meta["receiver"] in containers
    parts = np.any(list(scene.part_geoms(model).values()), axis=0)
    for c in data.contact[: data.ncon]:
        assert not (parts[c.geom1] or parts[c.geom2])


def test_check_cells_are_a_rack_of_ten_at_its_place():
    cells = scene.check_cells()
    assert len(cells) == 10
    assert np.allclose(np.mean(cells, axis=0)[:2], scene.CHECK_RACK_XY)
    assert np.isclose(cells[0][2], slot_positions((0.0, 0.0))[0][2])


def _put_ball(model, data, ball: int, xyz) -> None:
    adr = model.jnt_qposadr[model.body_jntadr[ball]]
    data.qpos[adr : adr + 3] = xyz
    data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]


def test_counters_find_a_ball_where_it_was_put(plain_and_extras):
    model = plain_and_extras[1]
    data = mujoco.MjData(model)
    ids = liquid.ball_body_ids(model)
    r = liquid.LIQUID.ball_radius
    _put_ball(model, data, ids[0], [TRAY_CENTRE[0] + 0.1, TRAY_CENTRE[1] - 0.1, scene.TRAY_FLOOR + r])
    _put_ball(model, data, ids[1], [WASTE_XY[0] + 0.03, WASTE_XY[1], scene.WASTE_FLOOR + r])
    _put_ball(model, data, ids[2], [0.2, 0.5, r])  # on the table, in neither
    _put_ball(model, data, ids[3], [TRAY_CENTRE[0], TRAY_CENTRE[1], 0.2])  # above the tray, still falling
    mujoco.mj_kinematics(model, data)
    tray, waste = scene.in_tray(data, ids), scene.in_waste(data, ids)
    assert tray[:4].tolist() == [True, False, False, False]
    assert waste[:4].tolist() == [False, True, False, False]


def test_a_dropped_ball_stays_in_the_waste_beaker(plain_and_extras):
    model = plain_and_extras[1]
    data = mujoco.MjData(model)
    lab.reset(model, data)
    ids = liquid.ball_body_ids(model)
    _put_ball(model, data, ids[0], [WASTE_XY[0] + 0.02, WASTE_XY[1], 0.25])
    for _ in range(600):
        mujoco.mj_step(model, data)
    assert scene.in_waste(data, ids)[0]
    assert data.xpos[ids[0], 2] < scene.WASTE_FLOOR + 2 * liquid.LIQUID.ball_radius
