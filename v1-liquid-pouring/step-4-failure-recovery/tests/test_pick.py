"""Fast checks of the pick check's rule (no simulation run)."""

import pytest

from pick.check import CLOSED_ON_NOTHING, EMPTY, STEADY, Feel, NotHeld
from recovery import boss


def test_closing_on_nothing_is_a_miss():
    with pytest.raises(NotHeld, match="closed on nothing"):
        Feel("arm1").closed(CLOSED_ON_NOTHING + EMPTY / 2)
    Feel("arm1").closed(0.042)  # stopped on a tube: no alarm


def test_slow_creep_is_no_alarm_but_closing_all_the_way_is():
    f = Feel("arm1")
    f.closed(0.0435)
    for i in range(1000):
        f.reading(0.0435 - 0.0031 * i / 1000, i * 0.002)  # seed 151: the opening crept 3.1 mm while held
    for i in range(STEADY - 1):
        f.reading(CLOSED_ON_NOTHING, i)  # a short knock
    f.reading(0.042, 0)
    with pytest.raises(NotHeld, match="not in them"):
        for i in range(STEADY):
            f.reading(CLOSED_ON_NOTHING + EMPTY / 2, 1 + i * 0.002)
    assert f.alarm_at is not None


def test_the_rule_is_in_the_book():
    assert boss.BY_ID["R27"].when == "picking"
    assert "| R27 |" in boss.table_markdown()
