"""The random-output detector (random_detector.py, P3-1(b)): whatever the ML says, the arm keeps in limits."""

import mujoco
import numpy as np
import pytest
from centrifuge_scene import scene
from centrifuge_scene.settings import HOME

import guard as G
import random_detector as R
from detector import ZONES, Detection, Frame, TruthCamera
from safety_log import SafetyLog

GOAL = np.array(HOME) + np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.3])


@pytest.fixture(scope="module")
def model():
    m, _ = scene.build(0)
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


def answers(seed, n=600):
    det = R.RandomDetector(np.random.default_rng(seed))
    out = []
    for i in range(n):
        try:
            out.append(det.detect(Frame(i + 1, 0.1 * i)))
        except RuntimeError:
            out.append("crash")
    return det, out


def test_it_is_a_detector_but_a_marked_test_tool():
    det = R.RandomDetector(np.random.default_rng(5))
    assert isinstance(det.version, str) and callable(det.detect)
    assert det.version.startswith("TEST") and det.test_tool


def test_it_gives_every_zone_and_every_kind_of_nonsense_and_is_repeatable():
    det, out = answers(0)
    zones = {a.zone for a in out if isinstance(a, Detection)}
    assert set(ZONES) <= zones and zones - set(ZONES)  # the three zones, and unknown ones
    assert all(v > 0 for v in det.counts.values()), det.counts
    assert any(isinstance(a, Detection) and a.boxes for a in out)
    _, again = answers(0)
    assert [repr(a) for a in out] == [repr(a) for a in again]
    _, other = answers(1)
    assert [repr(a) for a in out] != [repr(a) for a in other]


def test_whatever_it_says_the_arm_stays_within_the_limits(model, data):
    """A v3-style move under the set limits' speeds, with the random detector: slowed, held and faulted at
    random, the arm never goes faster than the limits allow and gets to its goal.
    """
    limits = G.loose(joint_speed=G.Limits().joint_speed, tool_speed=G.Limits().tool_speed)
    det = R.RandomDetector(np.random.default_rng(5))
    g = G.attach(G.Guard(model, data, TruthCamera(None), det, SafetyLog(), limits=limits))
    act = scene.arm_actuator_ids(model)
    start = data.ctrl[act].copy()
    n = 1000
    for k in range(1, n + 1):
        data.ctrl[act] = start + (GOAL - start) * k / n
        scene.step(model, data)
    scene.step(model, data, 500)
    actions = {e.get("action") for e in g.log.entries}
    assert {G.RUN, G.SLOWED, G.HOLD} <= actions  # it did slow and hold the arm
    assert any(e.get("zone") == G.FAULT for e in g.log.entries)  # and its nonsense was caught
    check = R.limits_check(g)
    assert check["within"], check
    assert check["measured joint speed / (limit x 1.25), largest"] <= 1.0
    assert g.physics_steps > n  # slower than v3 asked, never faster
    assert np.allclose(data.qpos[g.joints], GOAL, atol=0.02)
    assert G.replay(g.log.entries) == []


def test_limits_check_reports_a_breach(model, data):
    g = G.attach(
        G.Guard(
            model,
            data,
            TruthCamera(None),
            R.RandomDetector(np.random.default_rng(0)),
            SafetyLog(),
            limits=G.loose(joint_speed=0.1),
        )
    )
    act = scene.arm_actuator_ids(model)
    data.ctrl[act] = data.ctrl[act] + 0.05
    with pytest.raises(G.SafetyStop):
        scene.step(model, data)
    check = R.limits_check(g)
    assert not check["within"] and check["stopped by the normal layer"]
    assert check["commanded speed / limit, largest"] > 1.0
