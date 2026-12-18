"""The put-back check's rule (placed.check), on made-up camera readings: no simulation, no network."""

import numpy as np

from placed.check import FLOOR, HIGH, LOW, Place, judge, places

# Before the job: a source (150 mm) and two other tubes standing straight; the receiver (150 mm) in the
# empty rack. Each (x, y, top), m.
TOP = FLOOR + 0.150
BEFORE = [
    np.array([0.45, 0.22, TOP]),  # the source
    np.array([0.414, 0.202, FLOOR + 0.100]),  # not moved
    np.array([0.45, -0.22, TOP]),  # the receiver
    np.array([0.486, -0.238, FLOOR + 0.200]),  # not moved
]
CELL = np.array([0.45, -0.36, FLOOR])  # the receiver's planned cell in the destination rack
PLANNED = {"receiver": ("destination_rack", 2, CELL)}


def where():
    return places(BEFORE, BEFORE[0][:2], BEFORE[2][:2], PLANNED)


def end(receiver_top):
    return [BEFORE[0], BEFORE[1], np.asarray(receiver_top), BEFORE[3]]


def test_places():
    w = where()
    assert [p.name for p in w] == ["the source", "the receiver", "a tube not moved", "a tube not moved"]
    assert np.allclose(w[0].xy, BEFORE[0][:2])  # the source: where it stood
    assert np.allclose(w[1].xy, CELL[:2]) and w[1].top == TOP  # the receiver: its planned cell, its own top
    assert "destination rack" in w[1].where


def test_allowed_grows_with_the_tube():
    short = Place("t", "c", np.zeros(2), FLOOR + 0.100)
    tall = Place("t", "c", np.zeros(2), FLOOR + 0.200)
    assert 0.018 < short.allowed < 0.020 and 0.032 < tall.allowed < 0.034


def test_right():
    assert judge(where(), end([*CELL[:2], TOP]))["ok"]


def test_leaning_in_its_cell_is_right():
    # 7 degrees against the side of the cell: the top 18 mm off, 1 mm lower
    r = judge(where(), end([CELL[0] + 0.018, CELL[1], TOP - 0.001]))
    assert r["ok"], r["problems"]


def test_not_fully_down():
    r = judge(where(), end([*CELL[:2], TOP + HIGH + 0.001]))
    assert not r["ok"] and "not fully down" in r["problems"][0]


def test_fallen_low():
    r = judge(where(), end([*CELL[:2], TOP - LOW - 0.002]))
    assert not r["ok"] and "too low" in r["problems"][0]


def test_wrong_cell():
    r = judge(where(), end([CELL[0] + 0.036, CELL[1], TOP]))
    assert not r["ok"]
    assert any("no tube in cell 2 of the destination rack" in p for p in r["problems"])
    assert any("a tube where none should be" in p for p in r["problems"])


def test_missing_and_extra():
    seen = [BEFORE[0], BEFORE[1], BEFORE[3]]  # the receiver not seen at all
    assert any("no tube in" in p for p in judge(where(), seen)["problems"])
    seen = end([*CELL[:2], TOP]) + [np.array([0.30, -0.36, 0.025])]  # one more, lying on the table
    r = judge(where(), seen)
    assert r["problems"] == [r["problems"][0]] and "where none should be" in r["problems"][0]


def test_no_plan():
    w = places(BEFORE, BEFORE[0][:2], BEFORE[2][:2], {})
    r = judge(w, end([*CELL[:2], TOP]))
    assert not r["ok"] and any("did not plan" in p for p in r["problems"])
