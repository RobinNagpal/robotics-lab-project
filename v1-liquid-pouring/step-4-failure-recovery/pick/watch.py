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
        self.on_step = None  # called once per simulation step, if given (recovery.job films the pick with it)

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
            if self.on_step is not None and arm == "arm1":  # Arm B's script runs to the end: once per step
                self.on_step()
            yield


class Dropping(Checked):
    """Checked, with a tube made to drop on purpose, for tests: once ``drop[0]``'s gripper has risen
    ``drop[1]`` mm in the lift, all the grip is taken out of its finger pads (friction 0), and the tube falls
    back into its rack, as a tube does when the grip slips."""

    def __init__(self, *args, drop: tuple[str, float] | None = None, **kw):
        super().__init__(*args, **kw)
        self.drop = drop
        self.lift_from: dict[str, float] = {}  # pinch height at the close, per arm
        self.dropped: dict[str, float] = {}  # simulated time the drop was made, per arm

    def closed(self, arm: str) -> None:
        from carry import motion

        self.lift_from[arm] = motion.pinch(self.data, arm)[2]
        super().closed(arm)

    def _watched(self, script: Iterator, arm: str) -> Iterator:
        from carry import motion
        from lab_scene import scene as lab

        for step in super()._watched(script, arm):
            d = self.drop
            due = d and arm == d[0] and arm in self.lift_from and arm not in self.dropped
            if due and motion.pinch(self.data, arm)[2] - self.lift_from[arm] >= d[1] / 1000:
                m = self.model
                names = [m.geom(g).name for g in range(m.ngeom)]
                pads = [
                    g
                    for g, n in enumerate(names)
                    if n.startswith(f"{arm}/") and n.split("/")[-1] in lab.PAD_GEOMS
                ]
                m.geom_friction[pads, 0] = 0.0
                self.dropped[arm] = self.data.time
            yield step
