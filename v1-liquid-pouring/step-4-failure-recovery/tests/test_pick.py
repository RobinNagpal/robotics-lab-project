"""Fast checks of the pick check's rule (no simulation run)."""

import pytest

from pick.check import CLOSED_ON_NOTHING, NARROWER, STEADY, Feel, NotHeld
from recovery import boss


def test_closing_on_nothing_is_a_miss():
    with pytest.raises(NotHeld, match="closed on nothing"):
        Feel("arm1").closed(CLOSED_ON_NOTHING + 0.001)
    Feel("arm1").closed(0.042)  # stopped on a tube: no alarm


def test_normal_drift_is_no_alarm_but_closing_further_is():
    f = Feel("arm1")
    f.closed(0.042)
    for i in range(1000):
        f.reading(0.042 - 0.0012, i * 0.002)  # the most a normal lift drifted (1.2 mm)
    for i in range(STEADY - 1):
        f.reading(0.042 - NARROWER - 0.001, i)  # a short knock
    f.reading(0.042, 0)
    with pytest.raises(NotHeld, match="not in them"):
        for i in range(STEADY):
            f.reading(0.042 - 0.006, 1 + i * 0.002)
    assert f.alarm_at is not None


def test_the_rule_is_in_the_book():
    assert boss.BY_ID["R27"].when == "picking"
    assert "| R27 |" in boss.table_markdown()
