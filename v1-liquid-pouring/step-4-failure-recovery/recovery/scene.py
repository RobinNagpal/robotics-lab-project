"""The fixed parts failure recovery needs, added to the lab scene: a tray, a waste beaker and a check rack.

    tray          a shallow tray on the table under the pouring point. Balls that miss the receiver land
                  in it instead of rolling across the table, so they can be counted (and in a real lab,
                  wiped up in one place).
    waste beaker  a wide open container on the table, where Arm A can tip out a receiver that holds too
                  much (or the wrong thing) and start again.
    check rack    a fourth rack, like the others but fixed to the table, where Arm A puts a receiver that
                  has a problem, for a person to look at.

All three are fixed parts, and they are geoms of the world body itself, not bodies of their own: a new
body, even one with no joint, adds six numbers to the simulation's state (the force that may be pushed on
it), and the saved ends of Step 1b (step-2-pour/data/starts) would no longer load. Their geom names start
with "tray", "waste" and "check_rack"; their body is "world", the table's.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
from lab_scene import scene as lab
from lab_scene.racks import RACK_BOXES, RACK_MESHES, slot_positions
from lab_scene.settings import AUTOBIO, LAYOUT, LIQUID, RACK, RACK_PLASTIC, Material

TRAY = "tray"
WASTE = "waste"
CHECK_RACK = "check_rack"
PARTS = (TRAY, WASTE, CHECK_RACK)  # the start of each part's geom names
# The check rack's body, for code that names a rack by its body: putback.place.PutBack.plan ignores the
# rack's body while lowering a tube into its cell. This also ignores the table, the tray and the waste
# beaker for that last move (straight down into a cell); the arm's own check against the table stays.
CHECK_RACK_BODY = "world"

# The tray: centred under the pouring point, its inside this far either way (m: x, y). The racks stand
# at y = +-0.22 and reach 48 mm towards the middle (to y = +-0.172), so it stops 4 cm short of them. In a
# pour aimed 2 cm off the receiver, which emptied the whole source, it caught 93 to 97 % of the balls; the
# rest were flung out fast (the frictionless balls then slide away across the table).
TRAY_CENTRE = (LAYOUT.pour_point[0], LAYOUT.pour_point[1])
TRAY_HALF = (0.12, 0.13)
TRAY_HEIGHT = 0.02  # m: the walls' top above the table
TRAY_FLOOR = 0.003  # m: the floor's thickness
TRAY_WALL = 0.004  # m: the walls' thickness

# The waste beaker (m), on Arm A's side of the pouring point and on the source rack's side of the middle,
# where Arm A never goes in a normal run: at y = -0.12, under the line from Arm A's base to the empty
# rack, Arm A's wrist came within 45 mm of it while picking a receiver; here no arm comes within 8 cm
# (Step 1b, the pour and Step 3, replayed for 7 runs).
# Provisional: it has not yet been tried with Arm A tipping a receiver over it, and may move when it is.
WASTE_XY = (0.66, 0.12)
WASTE_RADIUS = 0.0475  # m: inside radius (95 mm across inside)
WASTE_HEIGHT = 0.09  # m: the rim above the table
WASTE_WALL = 0.004  # m: thick enough that a falling ball cannot pass through it in one step
WASTE_PIECES = 20  # flat wall pieces round the circle
WASTE_FLOOR = 0.004  # m

# The check rack: the standard 10-cell rack, fixed, on Arm A's side of the empty and destination racks
# (4 cm from them), turned a quarter turn so its two rows run away from Arm A and every cell is 33 to 46
# cm from Arm A's base. Arm A puts a receiver from the pouring point into each of its cells with its first
# way of holding it. Places that did not work: on the line of the other racks past the source rack (the
# destination rack's mirror image, y = 0.36), Arm B's wrist hit it while putting a source back in the
# source rack's far row; on the source rack's side next to Arm A (x = 0.68, y = 0.32), Arm A, holding the
# receiver as it does at the pour, had to swing a wrist joint half a turn on the way there; past the
# destination rack (y = -0.50) is out of Arm A's reach with a tube held upright. In a normal run no arm
# comes within 59 mm of it (Step 1b, the pour and Step 3, replayed for 7 runs).
CHECK_RACK_XY = (0.64, -0.30)
CHECK_RACK_YAW = math.pi / 2  # radians, about the vertical

# The tray camera (Phase 2's spill watcher): fixed on a pole over the table's front left corner, on Arm B's
# side, looking at the middle of the tray from 1 m away and 60 degrees down, its narrow lens filled by the
# tray. Chosen from 360 places round the tray (6 recorded spill runs): it saw 97 % of the tray floor and 92 %
# of the balls lying in it while the source was tipped, and no arm came within 29 cm of it. Straight above
# the tray, the arms and tubes hid 60 % of it. See docs/failure-recovery/phase-2/spill-watcher.
TRAY_CAMERA = "tray"
TRAY_CAMERA_LOOK = (225.0, 60.0, 1.0)  # degrees round from +x, degrees down, m from the tray's middle
TRAY_CAMERA_FOVY = 15.9  # degrees: 0.6 mm per pixel at the tray in a 640 x 480 picture


def tray_camera_pose() -> tuple[np.ndarray, np.ndarray]:
    """The tray camera's place and its xyaxes (its picture's right and up, in the world)."""
    az, el, dist = TRAY_CAMERA_LOOK
    a, e = math.radians(az), math.radians(el)
    centre = np.array([*TRAY_CENTRE, 0.0])
    pos = centre + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    ahead = (centre - pos) / np.linalg.norm(centre - pos)
    right = np.cross(ahead, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    return pos, np.concatenate([right, up])


# The lip camera (Phase 2's lip watcher): on a post across the table from the pour camera (on the source
# rack's side), 1.05 m from the place where the lip should be, looking at it 30 degrees down. With the pour
# camera it sees the lip's place over the receiver's opening in all three directions. Chosen from 514 places
# (lines of sight in 6 scenes, medium and large tubes, tilts 78 to 95 degrees): it saw the whole opening and
# the lip at every moment, no ball ever passed in front of the lip, no arm came within 58 cm of it, and it
# looks from 115 degrees round from the pour camera. Higher on the tray camera's pole was the other choice;
# there Arm A's wrist sits next to the opening and falling balls cover the lip a third of the time.
# See docs/failure-recovery/phase-2/lip-watcher.
LIP_CAMERA = "lip"
LIP_CAMERA_POS = (0.203, 0.920, 0.800)
LIP_CAMERA_AIM = (0.457, 0.0, 0.360)  # between the receiver's opening and the lip's planned place
LIP_CAMERA_FOVY = 8.2  # degrees: 15 cm of view top to bottom at the lip, 0.31 mm per pixel


def lip_camera_pose() -> tuple[np.ndarray, np.ndarray]:
    """The lip camera's place and its xyaxes (its picture's right and up, in the world)."""
    pos = np.array(LIP_CAMERA_POS)
    ahead = np.array(LIP_CAMERA_AIM) - pos
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    return pos, np.concatenate([right, up])


TRAY_LOOK = Material(friction=0.7, rgba=(0.30, 0.62, 0.38, 1.0))  # green plastic
WASTE_LOOK = Material(friction=0.5, rgba=(0.95, 0.55, 0.10, 0.55))  # orange, see-through
CHECK_LOOK = Material(friction=RACK_PLASTIC.friction, rgba=(0.85, 0.15, 0.15, 1.0))  # red: look at me

STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def add_extras(spec: mujoco.MjSpec) -> None:
    """Add the tray, the waste beaker and the check rack to the scene, as fixed parts of the world body, and
    the tray camera and the lip camera."""
    _add_tray(spec)
    _add_waste(spec)
    _add_check_rack(spec)
    pos, xyaxes = tray_camera_pose()
    spec.worldbody.add_camera(
        name=TRAY_CAMERA, pos=pos.tolist(), xyaxes=xyaxes.tolist(), fovy=TRAY_CAMERA_FOVY
    )
    pos, xyaxes = lip_camera_pose()
    spec.worldbody.add_camera(name=LIP_CAMERA, pos=pos.tolist(), xyaxes=xyaxes.tolist(), fovy=LIP_CAMERA_FOVY)


def _box(spec: mujoco.MjSpec, name: str, half, pos, look: Material, **kw) -> None:
    spec.worldbody.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(half),
        pos=list(pos),
        friction=[look.friction, 0.005, 0.0001],
        rgba=list(look.rgba),
        **kw,
    )


def _add_tray(spec: mujoco.MjSpec) -> None:
    hx, hy = TRAY_HALF
    t = TRAY_WALL
    x, y = TRAY_CENTRE
    _box(spec, "tray_floor", (hx + t, hy + t, TRAY_FLOOR / 2), (x, y, TRAY_FLOOR / 2), TRAY_LOOK)
    half_h = (TRAY_HEIGHT - TRAY_FLOOR) / 2
    z = TRAY_FLOOR + half_h
    # Walls outside the inside footprint, the long ones covering the corners.
    _box(spec, "tray_wall_xp", (t / 2, hy + t, half_h), (x + hx + t / 2, y, z), TRAY_LOOK)
    _box(spec, "tray_wall_xm", (t / 2, hy + t, half_h), (x - hx - t / 2, y, z), TRAY_LOOK)
    _box(spec, "tray_wall_yp", (hx, t / 2, half_h), (x, y + hy + t / 2, z), TRAY_LOOK)
    _box(spec, "tray_wall_ym", (hx, t / 2, half_h), (x, y - hy - t / 2, z), TRAY_LOOK)


def _add_waste(spec: mujoco.MjSpec) -> None:
    x, y = WASTE_XY
    outer = WASTE_RADIUS + WASTE_WALL
    spec.worldbody.add_geom(
        name="waste_floor",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[outer, WASTE_FLOOR / 2, 0],
        pos=[x, y, WASTE_FLOOR / 2],
        friction=[WASTE_LOOK.friction, 0.005, 0.0001],
        rgba=list(WASTE_LOOK.rgba),
    )
    # Flat pieces round a polygon whose inside touches the circle of WASTE_RADIUS; each a little longer
    # than its side, so the corners have no gaps.
    r = WASTE_RADIUS + WASTE_WALL / 2
    half_len = (WASTE_RADIUS + WASTE_WALL) * math.tan(math.pi / WASTE_PIECES) + 0.001
    half_h = (WASTE_HEIGHT - WASTE_FLOOR) / 2
    for i in range(WASTE_PIECES):
        a = 2 * math.pi * i / WASTE_PIECES
        _box(
            spec,
            f"waste_wall{i}",
            (WASTE_WALL / 2, half_len, half_h),
            (x + r * math.cos(a), y + r * math.sin(a), WASTE_FLOOR + half_h),
            WASTE_LOOK,
            quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)],
        )


def _add_check_rack(spec: mujoco.MjSpec) -> None:
    """The standard rack's meshes and collision boxes (as lab_scene.racks.add_rack), fixed, in red."""
    centre = np.array([CHECK_RACK_XY[0], CHECK_RACK_XY[1], RACK.height / 2])
    turn = _turn()
    quat = [math.cos(CHECK_RACK_YAW / 2), 0, 0, math.sin(CHECK_RACK_YAW / 2)]
    for part in RACK_MESHES:
        mesh_name = f"rack_{part}"
        if spec.mesh(mesh_name) is None:  # the scene's own racks have added them already
            spec.add_mesh(
                name=mesh_name,
                file=str(AUTOBIO / "rack" / "centrifuge_10slot_vis" / f"{part}_visual.obj"),
                scale=[0.001, 0.001, 0.001],
            )
        spec.worldbody.add_geom(
            name=f"{CHECK_RACK}_{part}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            pos=centre.tolist(),
            quat=quat,
            rgba=list(CHECK_LOOK.rgba),
            contype=0,
            conaffinity=0,
            group=2,
        )
    for i, (half, pos) in enumerate(RACK_BOXES):
        _box(spec, f"{CHECK_RACK}_box{i}", half, centre + turn @ pos, CHECK_LOOK, group=3, quat=quat)


def _turn() -> np.ndarray:
    c, s = math.cos(CHECK_RACK_YAW), math.sin(CHECK_RACK_YAW)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def part_geoms(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """For each part (PARTS), which of the model's geoms are its own: their names start with the part's."""
    names = [model.geom(g).name for g in range(model.ngeom)]
    return {p: np.array([n.startswith(p) for n in names]) for p in PARTS}


def check_cells() -> list[np.ndarray]:
    """Where a tube's bottom rests in each of the check rack's 10 cells (as putback.place.cells), numbered
    as the unturned rack's: 0 to 4 along the first row, 5 to 9 along the second."""
    centre = np.array([CHECK_RACK_XY[0], CHECK_RACK_XY[1], 0.0])
    return [centre + _turn() @ np.array(p) for p in slot_positions((0.0, 0.0))]


def build(seed: int) -> tuple[mujoco.MjModel, lab.Truth]:
    """The lab scene for ``seed`` with the tray, the waste beaker and the check rack."""
    return lab.build(seed, extras=add_extras)


def load(path: Path) -> tuple[mujoco.MjModel, mujoco.MjData, dict, dict]:
    """As pour.start.load: the model, the simulation at the end of Step 1b, the scene's containers and
    the run's notes; but in the scene with the recovery parts."""
    meta = json.loads(path.with_suffix(".json").read_text())
    model, truth = build(meta["seed"])
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, np.load(path.with_suffix(".npy")), STATE)
    mujoco.mj_forward(model, data)
    return model, data, truth.containers, meta


def in_tray(data: mujoco.MjData, ball_ids: np.ndarray) -> np.ndarray:
    """Which balls lie in the tray: centre over its inside and below the top of its walls."""
    p = data.xpos[ball_ids]
    over = np.all(np.abs(p[:, :2] - TRAY_CENTRE) < TRAY_HALF, axis=1)
    return over & (p[:, 2] < TRAY_HEIGHT + LIQUID.ball_radius)


def in_waste(data: mujoco.MjData, ball_ids: np.ndarray) -> np.ndarray:
    """Which balls are in the waste beaker: centre inside its wall and below its rim."""
    p = data.xpos[ball_ids]
    r = np.hypot(p[:, 0] - WASTE_XY[0], p[:, 1] - WASTE_XY[1])
    return (r < WASTE_RADIUS) & (p[:, 2] > 0) & (p[:, 2] < WASTE_HEIGHT)
