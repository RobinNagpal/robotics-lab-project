"""Speed and separation monitoring (``ssm.py``): the distances, the robot's outline and the guard's frames."""

import mujoco
import numpy as np
import pytest
from centrifuge_scene import scene
from centrifuge_scene.settings import HOME

import guard as G
import scene_plus
import sensing
import ssm
from detector import Detection, Frame
from safety_log import SafetyLog


@pytest.fixture(scope="module")
def model():
    m, _ = scene_plus.build(0)
    return m


@pytest.fixture
def data(model):
    d = mujoco.MjData(model)
    scene.reset(model, d)
    return d


@pytest.fixture(autouse=True)
def installed():
    G.install()
    yield
    G.uninstall()


def test_protective_distances_follow_iso_ts_15066():
    # S = v_h (T_r + T_s) + v_r T_r + v_r T_s + C + Z_d + Z_r, worked by hand.
    # Full speed: T_s = 0.3 + 0.05; 2.0 x 0.55 + 1.375 x 0.2 + 1.375 x 0.35 + 0.06 = 1.91625
    assert abs(ssm.STOP_FULL - 1.91625) < 1e-9
    # Reduced: T_s = 0.075 + 0.05; 2.0 x 0.325 + 0.34375 x (0.2 + 0.125) + 0.06
    assert abs(ssm.STOP_SLOW - (0.65 + 0.34375 * 0.325 + 0.06)) < 1e-9
    assert ssm.STOP_SLOW < ssm.STOP_FULL < ssm.WARNING
    # A hand at full speed can't cross the warning band between two frames.
    assert ssm.WARNING - ssm.STOP_FULL >= ssm.V_HAND / G.FRAME_HZ - 1e-9
    assert abs(ssm.T_REACT - (1 / G.FRAME_HZ + G.LATENCY)) < 1e-9


def _swing_and_stop(model, data, script):
    """The base joint swinging at 1.25 rad/s (the gripper at about 0.64 m/s); the detector says ``script``'s
    zones from the given times. Returns the gripper's speed when told, and the first stop.
    """

    class Camera:
        def capture(self, model, data, number):
            return Frame(number, float(data.time), None, {"hand": None})

    class Scripted:
        version = "scripted"

        def detect(self, frame):
            zone = "clear"
            for t0, z in script:
                if frame.time >= t0:
                    zone = z
            return Detection(zone, 1.0, "scripted")

    g = G.attach(G.Guard(model, data, Camera(), Scripted(), SafetyLog(), limits=G.loose()))
    act = scene.arm_actuator_ids(model)
    told = 0.0
    for k in range(1, 4000):
        target = np.array(HOME, dtype=float)
        target[0] += 1.25 * min(k * model.opt.timestep, 3.0)
        data.ctrl[act] = target
        scene.step(model, data)
        if g.stops and not told:
            told = g.stops[0].peak_speed
        if g.stops and g.stops[0].seconds is not None:
            break
    return told, g.stops[0]


def test_controlled_stop_from_full_speed_is_within_what_the_distances_assume(model, data):
    speed, stop = _swing_and_stop(model, data, [(1.5, "stop"), (2.2, "clear")])
    assert speed > 0.5
    assert stop.seconds <= ssm.stop_time(1.0)
    assert stop.distance <= speed * ssm.stop_time(1.0)


def test_controlled_stop_from_reduced_speed_is_within_what_the_distances_assume(model, data):
    speed, stop = _swing_and_stop(model, data, [(1.0, "warning"), (2.0, "stop"), (2.7, "clear")])
    assert stop.seconds <= ssm.stop_time(G.SLOW)
    assert stop.distance <= ssm.V_SLOW * ssm.stop_time(G.SLOW)


def test_zone_depends_on_the_speed_setting():
    gap = (ssm.STOP_SLOW + ssm.STOP_FULL) / 2
    assert ssm.zone(gap, ssm.FULL) == "stop"
    assert ssm.zone(gap, ssm.REDUCED) == "warning"
    assert ssm.zone(ssm.WARNING + 0.01, ssm.FULL) == "clear"
    assert ssm.zone(float("inf"), ssm.REDUCED) == "clear"
    assert ssm.speed_of(G.RUN, None) == ssm.FULL
    assert ssm.speed_of(G.RUN, 5.0) == ssm.FULL
    assert ssm.speed_of(G.SLOWED, G.SLOW_RAMP / 2) == ssm.FULL  # still braking: full-speed distance
    assert all(ssm.speed_of(a, G.SLOW_RAMP) == ssm.REDUCED for a in (G.SLOWED, G.HOLD, G.STOP))


def test_distance_to_a_straight_robot():
    robot = np.array([[0, 0, 0], [0, 0, 0.5], [0, 0, 1.0]], dtype=float)
    beside = np.array([[0.5, 0, 0.25]])
    assert ssm.distance(beside, robot) == pytest.approx(0.5 - ssm.ROBOT_RADIUS)
    above_tip = np.array([[0, 0, 1.3]])  # the payload sphere around the last point is the nearer surface
    assert ssm.distance(above_tip, robot) == pytest.approx(0.3 - ssm.PAYLOAD_RADIUS)
    assert ssm.distance(None, robot) == float("inf")


def _surface(model, data, g):
    t, pos, rot, size = (
        model.geom_type[g],
        data.geom_xpos[g],
        data.geom_xmat[g].reshape(3, 3),
        model.geom_size[g],
    )
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        m = model.geom_dataid[g]
        a, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
        return pos + model.mesh_vert[a : a + n] @ rot.T
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
        return pos + corners @ rot.T
    if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        r, h = size[0], size[1] + (size[0] if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0)
        ring = [[r * np.cos(a), r * np.sin(a), e * h] for e in (-1, 1) for a in np.linspace(0, 6.28, 12)]
        return pos + np.array(ring) @ rot.T
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return pos + np.vstack([np.eye(3), -np.eye(3)]) * size[0]
    return pos[None]


def test_the_outline_covers_every_shape_of_the_robot(model, data):
    """Every shape of the arm and gripper (visual ones too) is inside the outline, in 50 random poses."""
    rng = np.random.default_rng(0)
    joints = scene.arm_joint_ids(model)
    geoms = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("arm/")]
    for _ in range(50):
        data.qpos[joints] = [
            rng.uniform(*model.jnt_range[j]) if model.jnt_limited[j] else rng.uniform(-3, 3) for j in joints
        ]
        mujoco.mj_forward(model, data)
        robot = ssm.robot_points(model, data)
        for g in geoms:
            assert ssm.distance(_surface(model, data, g), robot) < 0, model.body(model.geom_bodyid[g]).name


def test_guard_puts_the_robot_and_its_speed_setting_on_every_frame(model, data):
    seen = []

    class Camera:
        def capture(self, model, data, number):
            return Frame(number, float(data.time), None, {"hand": None})

    class Detector:
        version = "spy"

        def detect(self, frame):
            seen.append(frame)
            return Detection("clear", 1.0, "spy", distance=float("inf"))

    G.attach(G.Guard(model, data, Camera(), Detector(), SafetyLog(), limits=G.loose()))
    for _ in range(300):
        scene.step(model, data)
    assert seen and all(f.robot is not None and f.robot.shape == (8, 3) for f in seen)
    assert all(f.speed == ssm.FULL for f in seen)


def test_guard_holds_a_person_inside_the_protective_distance(model, data):
    """With speed and separation monitoring and the perfect detector: a person reaching to the robot holds it,
    and never touches it while it moves.
    """
    person = sensing.Person(
        model, data, np.random.default_rng(3), first=(0.2, 0.3), pause=(30, 40), goals=("stop",), rule="ssm"
    )
    cam = sensing.SafetyCamera(person, np.random.default_rng(4), render=False)
    g = G.attach(G.Guard(model, data, cam, sensing.perfect_detector("ssm"), SafetyLog(), limits=G.loose()))
    person.speed = g.speed_setting
    g.before_physics.append(person.before_physics)
    act = scene.arm_actuator_ids(model)
    goal = np.array(HOME) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    for k in range(1, 6001):
        data.ctrl[act] = np.array(HOME) + (goal - np.array(HOME)) * k / 6000
        scene.step(model, data)
    person.finish(float(data.time))
    v = person.visits[0]
    assert v.deepest == "stop" and v.entered_stop is not None
    assert g.held_steps > 0 and v.contact_moving == 0
    logged = [e for e in g.log.entries if e.get("kind") == "detector" and e.get("gap") is not None]
    assert logged and {e["speed"] for e in logged} <= {ssm.FULL, ssm.REDUCED}


def test_reduced_speed_is_monitored(model, data, monkeypatch):
    """If slowing fails (the arm keeps its full speed when told to slow), the normal layer's reduced-speed
    check latches a stop, at a speed well inside the full-speed limits.
    """

    class Camera:
        def capture(self, model, data, number):
            return Frame(number, float(data.time), None, {"hand": None})

    class Warn:
        version = "warn"

        def detect(self, frame):
            return Detection("warning", 1.0, "warn")

    monkeypatch.setitem(G.SPEED, G.SLOWED, 1.0)  # the fault: "slow" no longer slows
    g = G.attach(G.Guard(model, data, Camera(), Warn(), SafetyLog()))
    act = scene.arm_actuator_ids(model)
    with pytest.raises(G.SafetyStop, match="at reduced speed"):
        for k in range(1, 3001):  # the shoulder turning at 1.0 rad/s: under the 1.6 rad/s limit
            data.ctrl[act] = np.array(HOME) + np.r_[1.0 * k * model.opt.timestep, np.zeros(5)]
            scene.step(model, data)
    assert g.normal.latched and "reduced speed" in g.normal.latched


def test_floor_scanner_slows_the_arm_before_the_hand_can_reach(model, data):
    """A person walking up trips the floor scanner; the arm is at reduced speed (ramp-down over) before the
    reach starts, and the log replays with the scanner's events.
    """
    person = sensing.Person(
        model,
        data,
        np.random.default_rng(3),
        first=(0.2, 0.3),
        pause=(30, 40),
        goals=("stop",),
        rule="ssm",
        walk_up=True,
    )
    cam = sensing.SafetyCamera(person, np.random.default_rng(4), render=False)
    scanner = sensing.FloorScanner(person)
    g = G.attach(
        G.Guard(
            model, data, cam, sensing.perfect_detector("ssm"), SafetyLog(), limits=G.loose(), scanner=scanner
        )
    )
    person.speed = g.speed_setting
    g.before_physics.append(person.before_physics)
    settings_at_reach = []
    g.before_physics.append(
        lambda m, d: settings_at_reach.append(g.speed_setting()) if person.reach is not None else None
    )
    act = scene.arm_actuator_ids(model)
    goal = np.array(HOME) + np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    for k in range(1, 6001):
        data.ctrl[act] = np.array(HOME) + (goal - np.array(HOME)) * k / 6000
        scene.step(model, data)
    person.finish(float(data.time))
    assert person.visits and settings_at_reach
    assert settings_at_reach[0] == ssm.REDUCED  # already slow when the hand starts
    assert sensing.SCANNER_RESPONSE + G.SLOW_RAMP < sensing.WALK_UP
    events = [e["event"] for e in g.log.entries if e.get("kind") == "scanner"]
    assert events[:2] == ["on", "off"]
    assert G.replay(g.log.entries) == []
    assert person.visits[0].contact_moving == 0
