"""Step 1b's pick and carry with the pick check on (pick.check): Step 1b's own code, unchanged, watched.

Each arm's script is wrapped: once the arm's fingers have closed and settled (Step 1b logs "lifting"), the
opening is checked, then read at every simulation step through the lift and the carry. An alarm is a
motion.Blocked, so Step 1b's coordinator stops the run there and reports it as the failure; the arms hold
still where they are (nothing has been poured yet, so nothing is lost), and a person is called (R27).
"""

from __future__ import annotations

from collections.abc import Iterator

from carry.episode import Coordinator

from .check import Feel, opening


class Checked(Coordinator):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.feel: dict[str, Feel] = {}

    def receiver_script(self, c, name: str) -> Iterator:
        from carry.episode import RECEIVER_ARM

        return self._watched(super().receiver_script(c, name), RECEIVER_ARM)

    def source_script(self, c, name: str) -> Iterator:
        from carry.episode import SOURCE_ARM

        return self._watched(super().source_script(c, name), SOURCE_ARM)

    def closed(self, arm: str) -> None:
        """Called once the arm's fingers have closed and settled, just before the lift."""
        feel = Feel(arm)
        self.feel[arm] = feel
        feel.closed(opening(self.model, self.data, arm))

    def _watched(self, script: Iterator, arm: str) -> Iterator:
        lifts = 0
        while True:
            try:
                next(script)
            except StopIteration as done:
                return done.value
            n = sum(1 for _, a, what in self.timeline if a == arm and what == "lifting")
            if n > lifts:
                lifts = n
                self.closed(arm)
            elif arm in self.feel:
                self.feel[arm].reading(opening(self.model, self.data, arm), self.data.time)
            yield
