"""The job sheet: what a person decides before the run, for one pour.

The boss (recovery.boss) never makes these choices itself. Changing the sheet changes what it does: for
example with ``pour_off`` False, too much liquid is marked instead of poured off.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class JobSheet:
    target_pct: float = 50.0  # how full the receiver should be
    allowed_pct: float = 2.0  # 48 to 52 %: the window the earlier steps were graded on
    max_fill_pct: float = 80.0  # never pour past this; over it the receiver is carried with care
    hard_max_pct: float = 90.0  # over this the receiver is not moved at all: a person is called
    harmless: bool = True  # water-like: a small spill is written down, not a reason to stop
    pour_off: bool = True  # extra liquid may be poured into the waste beaker
    small_spill_pct: float = 2.0  # a spill up to this much of the tube is "small"
    tries: int = 2  # tries of one fix (line up again, grip again) before the tube is marked
    topups: int = 3  # top-ups after the first pour, as in Step 2

    def as_dict(self) -> dict:
        return asdict(self)
