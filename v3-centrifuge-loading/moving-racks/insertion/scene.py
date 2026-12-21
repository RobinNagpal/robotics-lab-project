"""The training scene: a floating hand holding a capped tube above one cell of a rack that a script slides.

Why a floating hand and not v3's whole arm: the model only decides where the pinch point goes next (the
controller in core.py turns that into an aim); in v3 the arm program's inverse kinematics carries the aim
out. So training needs the hand to behave like v3's hand, not the arm itself, and leaving the arm out makes
every try many times cheaper on the GPU. What makes the hand behave like v3's:

- **lag and stiffness**: the hand is pulled to its aim by springs and dampers on three slides, with the
  damping 0.2 s times the stiffness (kv/kp), as v3's joints have (kp 2000, kv 400): a step of the aim is
  62 % done after 0.2 s, as measured on v3's arm.
- **the wrist sensor**: a force and torque sensor 0.1488 m above the pinch point, between the hand and the
  gripper, as v3's (its site on the gripper's base mount), with the gripper's mass (1.05 kg).
- **the grip**: the tube hangs from a small "carrier" that tilts a little against a spring. v3's grip also
  slips along the tube at a few newtons; here that ends the try instead (see GRIP_TILT). Letting go
  switches off the weld between the carrier and the tube.

The rack (a mocap body, moved by the script, as in v3 with ``moving_racks``) has only what the tube can
touch: the floor plate, the tip's seat, and the four bars of the top plate round the cell. The tube's
collision shape is one convex hull with v3's outline: 16 flat sides, each where one of v3's 16 wall boxes
has its outer face.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .core import PHYSICS_DT
from .geometry import (
    CAP_HEIGHT,
    CAP_OVERLAP,
    CAP_RADIUS,
    CAPPED_HEIGHT,
    PINCH_TO_TIP,
    RACK_HEIGHT,
    RACK_HOLE,
    RACK_PITCH,
    RACK_PLATE,
    SEAT_HALF,
    SEAT_HEIGHT,
    SEAT_WALL,
    TUBE_OUTLINE,
)

FT_ABOVE_PINCH = 0.1488  # m: v3's wrist sensor sits this far above the pinch point (measured)
GRIPPER_MASS = 1.053  # kg: v3's Robotiq 2F-85 (measured)
TUBE_MASS = 0.03  # kg: a capped tube with some liquid (randomised in training: env.randomize)
# The hand's slides, fitted to v3's arm (measured holding a tube at TRAVEL height): it gives 0.5 mm under a
# 2 N push (about 4000 N/m), and a 2 mm step of its aim is 0.06, 0.15, 0.41, 0.77, 1.27 mm done after 10, 20,
# 50, 100, 200 ms (v3: 0.06, 0.15, 0.41, 0.76, 1.24). The arm's own inertia, felt at the hand, is HAND_MASS.
# Randomised in training round these (env.randomize).
HAND_KP = 4000.0
HAND_LAG = 0.2
HAND_MASS = 2.0
# The grip tilts a little against a spring (N m/rad). It does not slide along the tube here: v3's grip slips
# once the push along the tube passes a few newtons (measured: 2 to 5 N), and a joint with friction that
# holds still needs about 10 times the solver work per step (too slow for training). So the grip is firm,
# and a push along the tube past the grip's limit (env: drawn 3 to 5 N per try) ends the try as "slipped".
GRIP_TILT = 3.0
GRIP_TILT_RANGE = 0.15
RACK_FRICTION = 0.6  # v3's rack plastic (the tube's is 0.5; MuJoCo uses the larger)
SIDES = 16  # v3's tubes: a ring of 16 wall boxes


def tube_hull() -> np.ndarray:
    """The capped tube's outside as points: 16 flat sides at v3's outline, then the cap."""
    corner = 1.0 / math.cos(math.pi / SIDES)  # a vertex between two sides is this much further out
    angles = [2 * math.pi * (i + 0.5) / SIDES for i in range(SIDES)]
    rings = [(z, r * corner) for z, r in TUBE_OUTLINE]
    cap_bottom = TUBE_OUTLINE[-1][0] - CAP_OVERLAP
    rings += [(cap_bottom, CAP_RADIUS * corner), (cap_bottom + CAP_HEIGHT, CAP_RADIUS * corner)]
    points = [[r * math.cos(a), r * math.sin(a), z] for z, r in rings for a in angles]
    return np.array(points)


def rack_boxes() -> list[tuple[list[float], list[float]]]:
    """(half sizes, position) of what the tube can touch, the cell's centre at the origin on the table."""
    t = RACK_PLATE
    reach = 1.5 * RACK_PITCH  # the plates reach past the neighbouring cells
    bar = (RACK_PITCH - RACK_HOLE) / 2  # half width of a top-plate bar between two holes
    top = RACK_HEIGHT - t / 2
    boxes = [([reach, reach, t / 2], [0.0, 0.0, t / 2])]  # floor plate
    a, w, h = SEAT_HALF + SEAT_WALL / 2, SEAT_WALL / 2, SEAT_HEIGHT / 2
    z = t + h
    boxes += [
        ([w, a + w, h], [a, 0.0, z]),
        ([w, a + w, h], [-a, 0.0, z]),
        ([a + w, w, h], [0.0, a, z]),
        ([a + w, w, h], [0.0, -a, z]),
    ]
    for s in (-1, 1):
        boxes.append(([bar, reach, t / 2], [s * RACK_PITCH / 2, 0.0, top]))
        boxes.append(([reach, bar, t / 2], [0.0, s * RACK_PITCH / 2, top]))
    return boxes


def build(start_height: float = 0.2) -> mujoco.MjModel:
    """The training scene, the pinch point at ``start_height`` over the cell (moved at every reset)."""
    spec = mujoco.MjSpec()
    o = spec.option
    o.timestep = PHYSICS_DT
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    o.solver = mujoco.mjtSolver.mjSOL_NEWTON
    o.iterations = 4
    o.ls_iterations = 8

    world = spec.worldbody
    spec.add_mesh(name="tube_hull", uservert=tube_hull().flatten().tolist())

    # Collision groups: the tube (type 1) touches only the rack and the table (type 2); the hand, nothing.
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], contype=2, conaffinity=1
    )
    rack = world.add_body(name="rack", mocap=True, pos=[0, 0, 0])
    for i, (half, pos) in enumerate(rack_boxes()):
        rack.add_geom(
            name=f"rack{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half,
            pos=pos,
            contype=2,
            conaffinity=1,
            friction=[RACK_FRICTION, 0.005, 0.0001],
            rgba=[0.2, 0.45, 0.8, 1],
        )

    wrist = world.add_body(name="wrist", pos=[0, 0, start_height], gravcomp=1.0)
    for axis, name in (([1, 0, 0], "x"), ([0, 1, 0], "y"), ([0, 0, 1], "z")):
        wrist.add_joint(name=f"hand_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, armature=HAND_MASS)
        spec.add_actuator(
            name=f"hand_{name}",
            target=f"hand_{name}",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            gainprm=[HAND_KP] + [0] * 9,
            biasprm=[0, -HAND_KP, -HAND_KP * HAND_LAG] + [0] * 7,
        )
    wrist.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0, 0], mass=0.1, contype=0, conaffinity=0)
    gripper = wrist.add_body(name="gripper", gravcomp=1.0)
    gripper.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.02, 0.04, 0.03],
        pos=[0, 0, 0.06],
        mass=GRIPPER_MASS,
        contype=0,
        conaffinity=0,
        rgba=[0.2, 0.2, 0.2, 0.5],
    )
    gripper.add_site(name="ft", pos=[0, 0, FT_ABOVE_PINCH])
    gripper.add_site(name="pinch", pos=[0, 0, 0])
    carrier = gripper.add_body(name="carrier", gravcomp=1.0)
    for axis, name in (([1, 0, 0], "x"), ([0, 1, 0], "y")):
        carrier.add_joint(
            name=f"grip_tilt_{name}",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=axis,
            stiffness=GRIP_TILT,
            damping=0.05,
            range=[-GRIP_TILT_RANGE, GRIP_TILT_RANGE],
            armature=0.002,
        )
    carrier.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], mass=0.05, contype=0, conaffinity=0
    )

    tube = world.add_body(name="tube", pos=[0, 0, start_height - PINCH_TO_TIP])
    tube.add_freejoint(name="tube")
    tube.add_geom(
        name="tube",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="tube_hull",
        mass=TUBE_MASS,
        contype=1,
        conaffinity=2,
        friction=[0.5, 0.005, 0.0001],
        rgba=[0.9, 0.95, 1.0, 0.6],
    )
    tube.add_site(name="tip", pos=[0, 0, 0])
    tube.add_site(name="cap", pos=[0, 0, CAPPED_HEIGHT])
    spec.add_equality(
        name="grip",
        type=mujoco.mjtEq.mjEQ_WELD,
        name1="carrier",
        name2="tube",
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        data=[0, 0, 0, 0, 0, -PINCH_TO_TIP, 1, 0, 0, 0, 1, 0],
        solref=[0.005, 1.0],
    )
    spec.add_sensor(
        name="push", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft"
    )
    spec.add_sensor(
        name="twist", type=mujoco.mjtSensor.mjSENS_TORQUE, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft"
    )
    return spec.compile()
