"""v3's sizes, copied here so the training needs nothing from v3 (it runs on Kaggle with this folder alone).

tests/test_geometry.py checks every number against v3's own settings, so the two cannot drift apart.
All lengths in metres.
"""

from __future__ import annotations

# The 50 ml tube (v3 settings.TUBE): its outer outline from the tip up, (height, radius).
TUBE_OUTLINE = (
    (0.0, 0.0048),
    (0.005, 0.0076),
    (0.010, 0.0108),
    (0.015, 0.0140),
    (0.105, 0.0146),
    (0.1146, 0.0140),
)
TUBE_RADIUS = 0.0146
CAP_RADIUS = 0.0175
CAP_HEIGHT = 0.0123
CAP_OVERLAP = 0.0073
CAPPED_HEIGHT = TUBE_OUTLINE[-1][0] + CAP_HEIGHT - CAP_OVERLAP  # 0.1196: tip to the cap's top

# The grip (v3 step-1-weigh/motion.py and weigh.py): the pinch point (between the finger pads) sits CAP_DEPTH
# under the cap's top, the tube hanging straight under it. A tube's tip rests REST above the rack's floor (its
# cone on the seat's walls); Step 1 lets go DROP above that.
CAP_DEPTH = 0.004
REST = 0.001
DROP = 0.002
PINCH_TO_TIP = CAPPED_HEIGHT - CAP_DEPTH  # 0.1156: the tip is this far under the pinch point

# The rack (v3 settings.RACK, racks.py): a floor plate and a top plate with square holes, cells 60 mm apart.
RACK_PITCH = 0.060
RACK_HOLE = 0.031  # the top plate's square hole: 0.9 mm of room each side of the 29.2 mm tube
RACK_HEIGHT = 0.060  # the top plate's top
RACK_PLATE = 0.004  # both plates' thickness; the floor plate's top is RACK_PLATE above the table
SEAT_HALF = 0.0062  # the tip's seat on the floor: four low walls round a 12.4 mm square
SEAT_HEIGHT = 0.004
SEAT_WALL = 0.002

# Heights the insertion works with, measured from where the tip rests (0 = seated).
REST_Z = RACK_PLATE + REST  # the tip's height above the table when seated
TOP_PLATE_H = RACK_HEIGHT - REST_Z  # 0.055: the tip at the top plate's top
