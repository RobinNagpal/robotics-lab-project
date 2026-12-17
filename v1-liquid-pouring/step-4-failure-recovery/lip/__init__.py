"""Phase 2's lip watcher: where the lip is over the receiver's opening, from the pour and lip cameras.

The simulation is loaded before PyTorch: the other way round, two copies of OpenMP load and the program stops.
"""

import mujoco  # noqa: F401
