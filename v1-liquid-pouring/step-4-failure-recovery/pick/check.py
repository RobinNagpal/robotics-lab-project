"""Is the tube really in the fingers after the pick? A rule on the finger opening, nothing else.

The gripper is told to close 4 mm narrower than the tube (lab_scene.scene.grip_command). Holding a tube,
the pads stop on its wall. Holding nothing, they close all the way to the command. A real gripper reports
its opening (and a Robotiq one also says itself whether it stopped on an object), so the robot can feel:

    at the close     the fingers stopped at the tube's width (40-44 mm)   -> a tube is between them
                     the fingers closed all the way (35.5 mm)             -> missed it
    lifting and      the fingers stay at about the tube's width           -> the tube came up with them
    carrying         the fingers close all the way                        -> no tube between them

"All the way" is within EMPTY of the fully closed opening, a fixed number for this gripper and command. Not
"some mm narrower than at the close": holding a tube, the opening creeps narrower by itself, slowly (the
simulated gripper's linkage settling: 3.1 mm over 50 s on seed 151, where Arm B waits long while Arm A
picks), and a limit relative to the close raised a false alarm there (18 Dec, the whole job).

A tube that rises with the gripper and then drops back into its cell (or never leaves it) is still
between the pads only while the pads are below its rim. The tube is gripped 3 cm under its rim and the
first lift is 10 cm straight up, so the pads always pass the rim during the lift and close: the robot feels
it before it moves sideways. A tube that slides down a little and is still held is not felt; it is still
in the fingers, which is what this check is about.

Measured 18 Dec (docs/failure-recovery/phase-2/pick-check): normal picks, both arms, medium and large
tubes, the opening drifts at most 1.2 mm narrower during the lift; a tube that stays in the rack or drops
back after rising 1, 2 or 5 cm makes the fingers close 5.6 to 7.8 mm further, every time to 35.5 mm (+-0.1).

None of this reads the simulator's state of the tube: only the gripper's own pads (the opening a gripper
reports).
"""

from __future__ import annotations

import mujoco
import numpy as np
from carry import motion

# m: the opening (between the pad bodies) when the fingers close on nothing with the pick's command
# (lab_scene.scene.grip_command for the tubes' width): measured 35.5 mm; holding a tube it is 41 to 44 mm.
CLOSED_ON_NOTHING = 0.0355
# m: the fingers this close to closed-on-nothing hold nothing (at the close, lifting or carrying)
EMPTY = 0.001
# readings in a row (one every simulation step, 2 ms) before the alarm: a knock must not raise it
STEADY = 15
RULE = "R27"


class NotHeld(motion.Blocked):
    """The pick check's alarm. A motion.Blocked, so Step 1b's coordinator stops the run where it is."""

    def __init__(self, arm: str, seen: str):
        super().__init__(f"{RULE}: {arm} {seen}")
        self.rule = RULE
        self.arm = arm
        self.seen = seen


def opening(model: mujoco.MjModel, data: mujoco.MjData, arm: str) -> float:
    """How far apart the arm's finger pads are (m): a real gripper reports this."""
    left = data.xpos[model.body(f"{arm}/gripper/left_pad").id]
    right = data.xpos[model.body(f"{arm}/gripper/right_pad").id]
    return float(np.linalg.norm(left - right))


class Feel:
    """The check for one arm's tube, from the close until the tube is handed on (the pour's own watchers
    take over there)."""

    def __init__(self, arm: str):
        self.arm = arm
        self.at_close: float | None = None
        self.low = 0  # readings in a row that were too narrow
        self.alarm_at: float | None = None  # simulated time of the alarm

    def closed(self, gap: float) -> None:
        """The fingers have closed and settled: did they stop on a tube?"""
        self.at_close = gap
        if gap < CLOSED_ON_NOTHING + EMPTY:
            raise NotHeld(self.arm, f"fingers closed on nothing ({gap * 1000:.1f} mm): the tube was missed")

    def reading(self, gap: float, t: float) -> None:
        """One reading while lifting or carrying."""
        if self.at_close is None:
            return
        self.low = self.low + 1 if gap < CLOSED_ON_NOTHING + EMPTY else 0
        if self.low >= STEADY:
            self.alarm_at = t
            raise NotHeld(
                self.arm,
                f"fingers closed all the way ({gap * 1000:.1f} mm, "
                f"{(self.at_close - gap) * 1000:.1f} mm further): the tube is not in them",
            )
