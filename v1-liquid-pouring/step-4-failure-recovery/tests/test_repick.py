"""Quick checks of the re-pick's planning helpers. The whole re-pick (a pour, put back, pick, carry) takes
several minutes a scene, so it is tried by recovery/try_repick.py instead."""

from pathlib import Path

import numpy as np
from pour import pour, start
from pour.tilt import Tilter

from recovery import repick

STARTS = Path(__file__).resolve().parents[2] / "step-2-pour" / "data" / "starts"


def test_transfers_step_1b_height_first_then_lowest_allowed():
    assert repick.transfers(0.206) == [0.45, 0.206 + 0.12]
    # Racks so tall that Step 1b's rule already crosses at the lowest height: one height only.
    assert repick.transfers(0.40) == [0.40 + 0.12]


def test_move_in_from_a_step_1b_end_needs_no_raise():
    """Where Step 1b ends, the pour's own way in is clear: move_in gives exactly it, raised by nothing."""
    model, data, containers, meta = start.load(STARTS / "seed151_size150.npy")
    source, receiver = meta["source"], meta["receiver"]
    c = containers[source]
    tilter = Tilter(model, data, source, c.height, c.radius)
    path, place, raised = repick.move_in(tilter, data, source, receiver, containers[receiver].height)
    expected, expected_place = pour.move_in_path(tilter, data, source, receiver, containers[receiver].height)
    assert raised == 0.0
    assert np.allclose(place, expected_place)
    assert np.allclose(path[-1], expected[-1])
    assert pour.LIP_UP == 0.020  # put back as it was
