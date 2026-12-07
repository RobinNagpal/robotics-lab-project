"""Event injection (inject.py) on v3's real scene, with a stand-in script that moves the arm as v3's steps do.

The guard runs with its real latency (0.1 s) and frame rate, as in the jobs.
"""

import types

import mujoco
import numpy as np
import pytest
from centrifuge_scene import scene
from centrifuge_scene.settings import HOME

import guard as G
import inject
from detector import PerfectDetector, TruthCamera
from safety_log import SafetyLog, verify

GOAL = np.array(HOME) + np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.3])
QUICK = dict(first=(0.3, 0.3), gap=(0.4, 0.4))  # fixed moments: the arm is moving at the first injection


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


class FakeClock:
    """The guard's wall clock for the slow-detector fault: the injector's sleep moves it on."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def setup(model, data, fault=None, estop=False, per_step=2, seed=0, guard_kw=None, **kw):
    clock = FakeClock()
    inj = inject.Injector(
        fault,
        estop=estop,
        per_step=per_step,
        rng=np.random.default_rng(seed),
        sleep=clock.sleep,
        **{**QUICK, **kw},
    )
    camera, detector = inj.wrap(TruthCamera(None), PerfectDetector())
    g = G.Guard(model, data, camera, detector, SafetyLog(), limits=G.loose(), clock=clock, **(guard_kw or {}))
    inj.bind(G.attach(g))
    return inj, g


def move(model, data, goal, seconds=1.0):
    act = scene.arm_actuator_ids(model)
    start = data.ctrl[act].copy()
    n = int(seconds / model.opt.timestep)
    for k in range(1, n + 1):
        data.ctrl[act] = start + (goal - start) * k / n
        scene.step(model, data)


@pytest.mark.parametrize("fault", inject.FAULTS)
def test_each_fault_holds_the_arm_in_time_and_restarts_after_one_second(model, data, fault):
    inj, g = setup(model, data, fault)
    inj.start_step(1)
    move(model, data, GOAL, 1.5)
    inj.end()  # the rest in an idle pause
    recs = inj.records
    assert len(recs) == 2 and all(r["step"] == 1 and r["type"] == fault for r in recs)
    assert recs[0]["in_pause"] is False and recs[0]["moving_at_hold"]  # the first one hit a moving arm
    for r in recs:
        assert r["caught"] and r["reasons"], r
        assert r["react_s"] <= inject.REACT + inject.TOLERANCE
        assert r["stop_s"] <= inject.STOP_ALLOWANCE + inject.TOLERANCE
        assert r["good_frames_before_restart_s"] >= G.CLEAR_FOR - inject.TOLERANCE
        assert r["passed"], r
    assert G.replay(g.log.entries) == []
    assert verify(g.log.entries, head=g.log.head) == []
    assert np.allclose(data.ctrl[scene.arm_actuator_ids(model)], GOAL)  # v3's script carried on


def test_late_frames_are_caught_as_old(model, data):
    inj, _ = setup(model, data, "late", per_step=1)
    inj.start_step(1)
    move(model, data, GOAL, 1.0)
    inj.end()
    assert any("late frame" in x for x in inj.records[0]["reasons"])


def test_emergency_stop_in_a_job_latches_holds_and_the_job_carries_on_after_the_reset(model, data):
    inj, g = setup(model, data, estop=True, per_step=2)
    inj.start_step(1)
    move(model, data, GOAL, 1.5)  # the SafetyStop never reaches the script: reset, then carried on
    inj.end()
    recs = inj.records
    assert len(recs) == 2
    for r in recs:
        assert r["latched"] and r["stayed_stopped"] and r["reset_alone_moves_nothing"], r
        assert r["action_after_reset"] == G.STOP
        assert r["stop_s"] <= inject.STOP_ALLOWANCE + inject.TOLERANCE
        assert r["reset_at"] - r["latched_at"] >= inject.ESTOP_HOLD
        assert r["passed"], r
    events = [e.get("event") for e in g.log.entries if e.get("kind") == "normal"]
    assert events == ["stop", "reset", "stop", "reset"]
    assert g.normal.latched is None
    assert G.replay(g.log.entries) == []
    scene.step(model, data, 1500)  # v3's script carries on (an arm.wait): the arm gets to its goal
    assert np.allclose(g.data.qpos[g.joints], GOAL, atol=0.02)


def test_emergency_stop_during_a_fast_move_carries_on_after_the_return_to_path(model, data):
    """A press while the arm moves fast (it lags its targets): the restart moves back onto v3's path first, so
    the normal layer (at the set joint limit) sees no jump and the job carries on.
    """
    inj, g = setup(model, data, estop=True, per_step=1, first=(0.25, 0.25))
    g.normal.joint_limit = np.full(6, 1.6)
    inj.start_step(1)
    move(model, data, GOAL, 0.35)  # 0.4 rad in 0.35 s: 1.14 rad/s
    inj.end()
    (r,) = inj.records
    assert r["passed"] and r["back_to_path_s"] > 0.02, r
    assert g.normal.latched is None
    assert g.measured_peak["joint"].max() <= 1.6 * G.MEASURED_MARGIN


def test_no_press_starts_during_the_return_to_path(model, data):
    """The next press falls due while the restart's return move is still going (found in the Package 3
    campaign, 7 Dec: seed 8, press 40, with a hand holding the arm during the return move). It waits until the
    return move is over, so every press is caught and reset and the job carries on.
    """
    inj, g = setup(model, data, estop=True, per_step=2, first=(0.25, 0.25), gap=(0.002, 0.002))
    g.normal.joint_limit = np.full(6, 1.6)
    inj.start_step(1)
    move(model, data, GOAL, 0.35)  # fast: the arm lags its targets, so the return move takes several ticks
    scene.step(model, data, 500)
    inj.end()
    assert len(inj.records) == 2
    first, second = inj.records
    assert first["back_to_path_s"] > 0.002, first
    assert second["start"] >= first["reset_at"] + first["back_to_path_s"] - 1e-6, (first, second)
    assert all(r["passed"] for r in inj.records), inj.records
    assert g.normal.latched is None


def test_finding_v3s_next_target_straight_after_a_reset_is_stopped_as_too_fast(model, data):
    """The guard as it is (4 Dec): after the reset, v3's next target sent straight away is a jump from where
    the arm stopped, and the normal layer latches a new stop. Safe (nothing moves), but a job cannot carry on
    without a return-to-path move. Evidence for the finding; the injector makes that move.
    """
    clock = FakeClock()
    g = G.attach(
        G.Guard(model, data, TruthCamera(None), PerfectDetector(), SafetyLog(), limits=G.loose(), clock=clock)
    )
    g.normal.joint_limit = np.full(6, 1.6)
    g.estop_at = 0.25
    act = scene.arm_actuator_ids(model)
    start = data.ctrl[act].copy()
    n = 350
    for k in range(1, n + 1):
        data.ctrl[act] = start + (GOAL - start) * k / n
        try:
            scene.step(model, data)
        except G.SafetyStop:
            g.hold(1.0)
            g.reset_stop()
            data.ctrl[act] = start + (GOAL - start) * k / n  # v3's next target, straight away
            before = g.data.qpos[g.joints].copy()
            with pytest.raises(G.SafetyStop, match="joint 1 would turn"):
                scene.step(model, data)
            assert np.abs(g.data.qpos[g.joints] - before).max() < 1e-3  # nothing moved
            return
    pytest.fail("the emergency stop never came")


def test_emergency_stop_pressed_during_a_fault(model, data):
    inj, g = setup(model, data, "missing", estop=True, per_step=1)
    inj.start_step(1)
    move(model, data, GOAL, 1.0)
    inj.end()
    (r,) = inj.records
    assert r["type"] == "missing+estop"
    assert r["caught"] and r["latched"] and r["passed"], r
    assert r["fault_seen"] < r["latched_at"] < r["end"]


def test_a_real_stop_still_ends_the_job(model, data):
    """Only the injected press is carried on; a limit breach still raises out of the script."""
    inj, g = setup(model, data, estop=True, per_step=1)
    g.normal.limits = G.loose(joint_speed=0.1)
    g.normal.joint_limit = np.full(6, 0.1)
    inj.start_step(1)
    with pytest.raises(G.SafetyStop, match="rad/s"):
        move(model, data, GOAL, 1.0)


def test_injections_are_repeatable(model):
    def run(seed):
        d = mujoco.MjData(model)
        scene.reset(model, d)
        inj, _ = setup(model, d, "dead_camera", per_step=3, seed=seed, first=(0.2, 1.0), gap=(0.3, 1.0))
        inj.start_step(1)
        move(model, d, GOAL, 2.0)
        inj.end()
        G.uninstall()
        G.install()
        return [(r["start"], r["hold_at"], r["restart_at"]) for r in inj.records]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_steps_with_no_time_get_their_injections_in_a_pause(model, data):
    inj, _ = setup(model, data, "missing", per_step=1)
    inj.start_step(1)
    move(model, data, GOAL, 1.2)
    inj.start_step(2)  # planning: no simulated time
    inj.start_step(3)  # Step 2's injection is made first, in a pause
    move(model, data, np.array(HOME), 1.5)
    inj.end()
    steps = [(r["step"], r["in_pause"]) for r in inj.records]
    assert steps == [(1, False), (2, True), (3, False)]
    assert inj.paused_seconds[2] > 0 and inj.paused_seconds[1] == 0
    s = inject.summarise(inj.records, inj.per_step)
    assert s["made"] == 3 and s["passed"] == 3 and s["asked"] == 5 and s["made in idle pauses"] == 1


def test_a_fault_the_watchdog_cannot_see_is_recorded_as_failed(model, data):
    """With the same-picture check switched off, repeated pictures go unseen: the record must say so."""
    inj, _ = setup(model, data, "repeated", per_step=1, guard_kw={"frozen_frames": None})
    inj.start_step(1)
    move(model, data, GOAL, 1.5)
    inj.end()
    (r,) = inj.records
    assert not r["caught"] and not r["passed"]
    assert inject.summarise(inj.records, 1)["failed"][0]["n"] == 1


def test_judge_fails_a_restart_before_one_second():
    rec = {
        "first_due": 1.0,
        "fault_seen": 1.0,
        "hold_at": 1.0,
        "moving_at_hold": True,
        "still_at": 1.3,
        "fault_cleared": 2.0,
        "restart_at": 2.5,
        "moved_while_faulted": False,
    }
    assert not inject.judge(rec)["passed"]
    assert inject.judge({**rec, "restart_at": 3.0})["passed"]
    assert not inject.judge({**rec, "hold_at": 1.2, "still_at": 1.5})["passed"]  # 200 ms to hold
    assert not inject.judge({**rec, "still_at": 1.4})["passed"]  # 0.4 s to stand still


def test_patched_steps_follows_v3s_entry_points_and_puts_them_back():
    class Weigher:
        def weigh_all(self, cells):
            return ["w"]

    class Loader:
        def __init__(self, arm):
            self.arm = arm

    weigh = types.SimpleNamespace(Weigher=Weigher)
    solver = types.SimpleNamespace(plan_load=lambda readings: "plan")
    rotor = types.SimpleNamespace(Loader=Loader)
    report = types.SimpleNamespace(camera_check=lambda *a: {"seen": 1})
    originals = (Weigher.weigh_all, solver.plan_load, Loader.__init__, report.camera_check)
    inj = inject.Injector("missing", per_step=1)
    seen = []
    inj.start_step = seen.append
    inj.end = lambda: seen.append("end")
    with inject.patched_steps(inj, weigh, solver, rotor, report):
        assert Weigher().weigh_all([]) == ["w"]
        assert solver.plan_load({}) == "plan"
        assert Loader("arm").arm == "arm"
        assert report.camera_check() == {"seen": 1}
    assert seen == [1, 2, 3, 4, 5, "end"]
    assert (Weigher.weigh_all, solver.plan_load, Loader.__init__, report.camera_check) == originals


def test_unknown_or_empty_injection_is_refused():
    with pytest.raises(ValueError):
        inject.Injector("glare")
    with pytest.raises(ValueError):
        inject.Injector(None, estop=False)


def test_run_guarded_offers_every_fault():
    import run_guarded

    assert run_guarded.FAULT_TYPES == inject.FAULTS
