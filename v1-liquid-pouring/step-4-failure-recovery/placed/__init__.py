"""Phase 2's put-back check: after the put back, are all the tubes standing in the cells they should be in?

One picture from the overhead camera (Step 0's camera, no new one), with its depth picture; Step 0's trained
detector finds the tubes; a fixed rule compares where they stand with where the job says they should be. It
never reads the simulator: the simulator's own values only grade it (placed.evaluate).

look       the overhead picture -> each tube's top (x, y, height) and each rack's place
check      where each tube should be (places) and the rule that compares (judge)
live       the check in the live run, after the put back (``--watchers phase2``)
evaluate   the test: failures made on purpose in quickly built scenes, graded by the simulator

The simulation is loaded before PyTorch: the other way round, two copies of OpenMP load and the program stops.
"""

import mujoco  # noqa: F401
