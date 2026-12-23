"""The copied sizes match v3's own (skipped where v3's simulation-environment is not next to this folder)."""

import sys
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[2] / "simulation-environment"
STEP1 = Path(__file__).resolve().parents[2] / "step-1-weigh"
pytestmark = pytest.mark.skipif(not SIM.exists(), reason="v3's simulation-environment is not here")


def test_geometry_matches_v3():
    sys.path[:0] = [str(SIM)]
    from centrifuge_scene import racks
    from centrifuge_scene.settings import CAP_OVERLAP, RACK, TUBE

    from insertion import geometry as g

    assert TUBE.outline == g.TUBE_OUTLINE
    assert pytest.approx(TUBE.radius) == g.TUBE_RADIUS
    assert TUBE.cap_radius == g.CAP_RADIUS and TUBE.cap_height == g.CAP_HEIGHT
    assert g.CAP_OVERLAP == CAP_OVERLAP
    assert pytest.approx(TUBE.capped_height) == g.CAPPED_HEIGHT
    assert (
        RACK.pitch,
        RACK.hole,
        RACK.height,
        RACK.plate,
    ) == (g.RACK_PITCH, g.RACK_HOLE, g.RACK_HEIGHT, g.RACK_PLATE)
    assert (g.SEAT_HALF, g.SEAT_HEIGHT, g.SEAT_WALL) == (racks.SEAT_HALF, racks.SEAT_HEIGHT, racks.SEAT_WALL)


def test_grip_matches_step1():
    text_motion = (STEP1 / "motion.py").read_text()
    text_weigh = (STEP1 / "weigh.py").read_text()
    from insertion import geometry as g

    assert f"CAP_DEPTH = {g.CAP_DEPTH}" in text_motion
    assert f"REST = {g.REST}" in text_weigh
    assert f"DROP = {g.DROP}" in text_weigh
