"""Event injection in real v3 jobs (test plan, new work item 8): camera and detector faults and the emergency
stop, at random moments spread over v3's Steps 1 to 5, each with the guard's reaction recorded. For P2-14,
P3-1, P3-2, P3-6 and P3-8.

**What is injected.** One type per run (``run_guarded.py --fault TYPE``, ``--estop``, or both):

- camera faults (``FaultCamera`` wraps the safety camera): ``late`` (from the fault's start the camera hands
  over the frame taken 200 ms before, numbers and times as they were: a delayed stream), ``frozen`` (the same
  frame again, number and time unchanged), ``repeated`` (the same picture with new numbers and times),
  ``missing`` (no frame), ``dead_camera`` (the camera raises an error);
- detector faults (``FaultDetector`` wraps the detector): ``detector_crash`` (it raises an error),
  ``nonsense`` (an answer that makes no sense: an unknown zone, a score that is not a number or not in 0 to 1,
  another model's version, or not a detection at all), ``slow_detector`` (the right answer, too late: it
  takes longer than the guard's time budget, in real wall-clock time);
- the emergency stop (``--estop``): pressed through the guard's own ``estop_at``. The normal layer latches a
  stop and raises ``SafetyStop`` out of v3's script, as it does for a real press. Here that is caught: the arm
  is kept stopped for ``ESTOP_HOLD`` (1 s, with the camera and the person going on), the operator resets the
  stop, and v3's script is restarted from where it was cut off, so one job can take many presses. The
  restart first moves the arm back onto v3's path from where it stopped, at most ``G.CATCH_UP_SPEED``, every
  command checked by the normal layer (a robot program's return-to-path move): v3's next target can be up to
  0.1 rad ahead of where the arm stopped, and sent straight away the normal layer stops it as too fast (found
  in the first smoke run, 4 Dec; ``tests/test_inject.py``). With ``--fault`` as well, the stop is pressed
  halfway through each fault.

Each fault lasts ``fault_seconds`` (0.5 s: five frames).

**When.** ``patched_steps`` wraps v3's step entry points from outside (no v3 file changes) so the injector
knows which step the job is in: Step 1 starts at ``Weigher.weigh_all``, Step 2 at ``solver.plan_load``,
Step 3 when the plan is ready, Step 4 at ``Loader()``, Step 5 at ``report.camera_check``. Within a step the
first injection comes ``FIRST`` seconds in and each next one ``GAP`` seconds after the last is over (the arm
back at work, or given up on), all drawn from the run's own seeded random numbers, so a run is repeatable.
Steps 2 and 5 take no simulated time (Step 2 is planning; Step 5 is the rotor camera's look and the report),
and a moving step can end before all its injections are made. Then the rest are made in an **idle pause**
before the next step starts: the arm stands where the step left it, the camera and the person go on, and
v3's script carries on after the pause. Each record says whether it was made in a pause.

**What is recorded** for each injection (``Injector.records``): the time, the step, the type, the guard's
state just before (run, slow, hold, fault, stop), the fault reasons it logged, when the first affected frame's
decision was due, when the watchdog saw the fault, when the arm was told to hold, when it stood still, when
the fault cleared (the first good frame) and when the arm went back to work. ``judge`` then checks P2-14's
pass: the hold within ``REACT`` (150 ms) of the first bad frame's decision, the arm standing still within the
stop allowance (``ssm.stop_time(1.0)``, 0.35 s) of the hold, no motion while the fault lasted, and the restart
only after 1 s of good frames. For the emergency stop: latched, standing still within the allowance, not
moving away from where it is held until the reset (it only settles into its held position), and the reset
alone does not change the arm's targets or its stop.

    inj = Injector("missing", estop=False, per_step=20, rng=np.random.default_rng([0, seed, 4]))
    camera, detector = inj.wrap(camera, detector)
    guard = inj.bind(Guard(model, data, camera, detector, log, ...))
    with patched_steps(inj):
        run.run_seed(...)
    inj.close()
    rows = inj.records; summary = summarise(inj.records, inj.per_step)
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
from centrifuge_scene import scene

import guard as G
import ssm
from detector import CLEAR, Detection, Frame

CAMERA_FAULTS = ("late", "frozen", "repeated", "missing", "dead_camera")
DETECTOR_FAULTS = ("detector_crash", "nonsense", "slow_detector")
FAULTS = CAMERA_FAULTS + DETECTOR_FAULTS
STEPS = (1, 2, 3, 4, 5)

FAULT_SECONDS = 0.5  # s each fault lasts (five frames)
FIRST = (0.5, 6.0)  # s from a step's start to its first injection
GAP = (2.0, 6.0)  # s from one injection being over to the next
LATE_BY = 0.2  # s: how old the frames of a late camera are
ESTOP_HOLD = 1.0  # s the arm is kept stopped after a press, before the operator's reset
GIVE_UP = 30.0  # s after a fault (or a reset) to wait for the arm to go back to work before moving on
MISSED_AFTER = 0.5  # s after a fault's end with no fault seen: recorded as missed
NOISE_PIXELS = 8  # the small noise picture given to frames that have none (see FaultCamera)

# P2-14's pass (test plan 6.3): the hold within 150 ms, then the stop ramp.
REACT = G.MAX_FRAME_AGE  # s from the first bad frame's decision being due to the hold
STOP_ALLOWANCE = ssm.stop_time(1.0)  # s from the hold to standing still (0.35: the ramp and settling)
# rad: while the stop is latched the arm may only settle onto where it is held (it creeps the last fraction of
# a millimetre into its held targets); moving away from them by more than this counts as moving.
AWAY_RAD = 1e-4
TOLERANCE = 0.0015  # s: one physics step (1 ms) and rounding


def state_of(g: G.Guard) -> str:
    """What the guard is doing now, in one word: stop, fault, hold, slow or run."""
    if g.normal.latched:
        return "stop"
    if g.fault:
        return "fault"
    return g.action


# --- the wrappers ------------------------------------------------------------------------------------------


class FaultCamera:
    """The guard's camera, going wrong while the injector says a camera fault is on.

    Frames without a picture (the perfect and random detectors need none) get a small noise picture, as a real
    camera's sensor noise, so the watchdog's same-picture check has a picture to compare.
    """

    def __init__(self, inner, injector: Injector):
        self.inner = inner
        self.injector = injector
        self.recent: deque = deque(maxlen=8)
        self.before: Frame | None = None  # the last frame handed over before the fault
        self.rng = np.random.default_rng(injector.rng.integers(2**32))

    def __getattr__(self, name):  # last_distance, close, ...: the real camera's
        return getattr(self.inner, name)

    def capture(self, model, data, number):
        frame = self.inner.capture(model, data, number)
        if isinstance(frame, Frame) and frame.image is None:
            noise = self.rng.integers(0, 256, (NOISE_PIXELS, NOISE_PIXELS, 3), dtype=np.uint8)
            frame = replace(frame, image=noise)
        t = float(data.time)
        kind = self.injector.fault_now(t, CAMERA_FAULTS)
        if kind is None:
            self.recent.append(frame)
            self.before = frame
            return frame
        self.injector.affected(t + self.injector.latency())
        self.recent.append(frame)
        match kind:
            case "missing":
                return None
            case "dead_camera":
                raise OSError("camera gone (injected)")
            case "late":
                old = [f for f in self.recent if f.time <= t - LATE_BY + 1e-9]
                return old[-1] if old else None
            case "frozen":
                return self.before
            case "repeated":
                if self.before is None or self.before.image is None:
                    return frame
                return replace(frame, image=self.before.image)
        return frame


class FaultDetector:
    """The guard's detector, going wrong while the injector says a detector fault is on."""

    NONSENSE = ("zone", "nan", "score", "negative", "version", "type")

    def __init__(self, inner, injector: Injector):
        self.inner = inner
        self.injector = injector
        self.version = inner.version
        self.rng = np.random.default_rng(injector.rng.integers(2**32))

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def detect(self, frame):
        g = self.injector.guard
        t = float(g.data.time) if g is not None else float(frame.time)
        kind = self.injector.fault_now(t, DETECTOR_FAULTS)
        if kind is None:
            return self.inner.detect(frame)
        self.injector.affected(t)
        match kind:
            case "detector_crash":
                raise RuntimeError("detector crashed (injected)")
            case "nonsense":
                how = str(self.rng.choice(self.NONSENSE))
                return {
                    "zone": Detection("banana", 0.5, self.version),
                    "nan": Detection(CLEAR, math.nan, self.version),
                    "score": Detection(CLEAR, 2.0, self.version),
                    "negative": Detection(CLEAR, -0.5, self.version),
                    "version": Detection(CLEAR, 1.0, "v-unknown"),
                    "type": {"zone": CLEAR},
                }[how]
            case "slow_detector":
                det = self.inner.detect(frame)
                budget = g.detector_budget if g is not None else G.DETECTOR_BUDGET
                self.injector.sleep(budget + 0.05)
                return det
        return self.inner.detect(frame)


# --- the injector ------------------------------------------------------------------------------------------


class Injector:
    """Schedules the injections over v3's steps, makes them, and records the guard's reaction to each."""

    def __init__(
        self,
        fault: str | None = None,
        estop: bool = False,
        per_step: int = 20,
        rng: np.random.Generator | None = None,
        fault_seconds: float = FAULT_SECONDS,
        first: tuple[float, float] = FIRST,
        gap: tuple[float, float] = GAP,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if fault is not None and fault not in FAULTS:
            raise ValueError(f"unknown fault {fault!r} (one of {', '.join(FAULTS)})")
        if fault is None and not estop:
            raise ValueError("nothing to inject: give a fault, the emergency stop, or both")
        self.fault, self.estop = fault, estop
        self.per_step = int(per_step)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.fault_seconds = fault_seconds
        self.first, self.gap = first, gap
        self.sleep = sleep
        self.guard: G.Guard | None = None
        self.step: int | None = None
        self.started = {k: 0 for k in STEPS}
        self.step_start: dict[int, float] = {}
        self.paused_seconds = {k: 0.0 for k in STEPS}
        self.next_at = math.inf
        self.active: dict | None = None
        self.pausing = False
        self.returning = False  # the restart's return-to-path move is going: no new injection starts in it
        self.records: list[dict] = []

    @property
    def kind(self) -> str:
        return "+".join(k for k in (self.fault, "estop" if self.estop else None) if k)

    def latency(self) -> float:
        return self.guard.latency if self.guard is not None else G.LATENCY

    def now(self) -> float:
        return float(self.guard.data.time) if self.guard is not None else 0.0

    # --- setting up

    def wrap(self, camera, detector):
        """The camera and detector to give the guard: wrapped when this run injects their faults."""
        if self.fault in CAMERA_FAULTS:
            camera = FaultCamera(camera, self)
        if self.fault in DETECTOR_FAULTS:
            detector = FaultDetector(detector, self)
        return camera, detector

    def bind(self, guard: G.Guard) -> G.Guard:
        """Watch ``guard`` (before every physics step), and, with the emergency stop, carry v3's script on
        after each injected press.
        """
        self.guard = guard
        guard.before_physics.append(self.before_physics)
        if self.estop:
            plain = guard.step

            def step(n: int = 1) -> None:
                self._through_estops(plain, n)

            guard.step = step
        return guard

    # --- v3's steps

    def start_step(self, k: int) -> None:
        """v3 moved on to Step ``k``: first make the last step's remaining injections (in a pause)."""
        if self.step is not None and self.step != k:
            self._pause(self.step)
        self.step = k
        t = self.now()
        self.step_start.setdefault(k, round(t, 4))
        if self.active is None:
            self.next_at = t + float(self.rng.uniform(*self.first))

    def end(self) -> None:
        """The last step's remaining injections, then no more."""
        if self.step is not None:
            self._pause(self.step)
        self.step = None

    def _pause(self, k: int) -> None:
        """Idle ticks (the arm standing with v3's last targets) until Step ``k``'s injections are made."""
        g = self.guard
        if g is None or k not in STEPS:
            return
        t0 = float(g.data.time)
        each = self.gap[1] + self.fault_seconds + GIVE_UP + ESTOP_HOLD
        limit = t0 + self.first[1] + self.per_step * each
        self.pausing = True
        try:
            while (self.started[k] < self.per_step or self.active is not None) and g.data.time < limit:
                scene.step(g.model, g.data, 1)  # through the module, so through the guard
        finally:
            self.pausing = False
            self.paused_seconds[k] += float(g.data.time) - t0

    # --- during the job

    def fault_now(self, t: float, group: tuple[str, ...]) -> str | None:
        a = self.active
        if a is None or self.fault not in group or "end" not in a:
            return None
        return self.fault if a["start"] - 1e-9 <= t < a["end"] - 1e-9 else None

    def affected(self, due: float) -> None:
        a = self.active
        if a is not None:
            a["frames_affected"] += 1
            if a["first_due"] is None:
                a["first_due"] = due

    def before_physics(self, model, data) -> None:
        t = float(data.time)
        if self.active is not None:
            self._watch(self.active, t)
        g = self.guard
        if (
            self.active is None
            and self.step in STEPS
            and self.started[self.step] < self.per_step
            and t >= self.next_at - 1e-9
            and not g.normal.latched
            and not self.returning
        ):
            self._start(t)

    def _start(self, t: float) -> None:
        g = self.guard
        k = self.step
        self.started[k] += 1
        a = {
            "n": sum(self.started.values()),
            "type": self.kind,
            "step": k,
            "start": t,
            "in_pause": self.pausing,
            "before": state_of(g),
            "hold_at": None,
            "moving_at_hold": None,
            "still_at": None,
            "restart_at": None,
        }
        if self.fault:
            a.update(
                end=t + self.fault_seconds,
                first_due=None,
                frames_affected=0,
                fault_seen=None,
                fault_cleared=None,
                reasons=[],
                moved_while_faulted=False,
            )
        if self.estop:
            a.update(
                estop_at=t + (self.fault_seconds / 2 if self.fault else 0.0),
                latched_at=None,
                settled_before_reset_rad=0.0,
                moved_away_before_reset_rad=0.0,
                reset_at=None,
                reset_kept_targets=None,
                action_after_reset=None,
                back_to_path_s=None,
            )
            g.estop_at = a["estop_at"]
        self.active = a

    def _watch(self, a: dict, t: float) -> None:
        g = self.guard
        held = g.action in (G.HOLD, G.STOP)
        speed = float(np.abs(g.data.qvel[g.dofs]).max())
        if self.estop and a["latched_at"] is None and g.normal.latched:
            a["latched_at"] = t
        # The hold this injection is about: the fault's first hold, or the stop's latch.
        due = a.get("first_due")
        if self.estop and not self.fault:
            due = a["latched_at"]
        if a["hold_at"] is None and held and due is not None and t >= due - 1e-9:
            a["hold_at"] = t
            a["moving_at_hold"] = speed >= G.STOPPED
        if a["hold_at"] is not None and a["still_at"] is None and speed < G.STOPPED:
            a["still_at"] = t
            a["_q_still"] = g.data.qpos[g.joints].copy()
        if self.estop and a["reset_at"] is None and "_q_still" in a and g.normal.latched:
            q = g.data.qpos[g.joints]
            moved = float(np.abs(q - a["_q_still"]).max())
            a["settled_before_reset_rad"] = max(a["settled_before_reset_rad"], moved)
            target = g.applied[:6]  # where the stop holds the arm
            away = float(np.abs(q - target).max() - np.abs(a["_q_still"] - target).max())
            a["moved_away_before_reset_rad"] = max(a["moved_away_before_reset_rad"], away)
        if self.fault:
            if g.fault and a["fault_seen"] is None:
                a["fault_seen"] = t
            if g.fault and g.fault[:60] not in a["reasons"] and len(a["reasons"]) < 6:
                a["reasons"].append(g.fault[:60])
            if a["fault_seen"] is not None and a["fault_cleared"] is None:
                if g.fault is None:
                    a["fault_cleared"] = t
                elif not held:
                    a["moved_while_faulted"] = True
        fault_done = not self.fault or a["fault_cleared"] is not None
        estop_done = not self.estop or a["reset_at"] is not None
        if fault_done and estop_done and a["hold_at"] is not None and g.action in (G.RUN, G.SLOWED):
            a["restart_at"] = t
            return self._finish(a, t)
        over = a.get("end", a.get("estop_at", a["start"]))
        if self.fault and a["fault_seen"] is None and t > a["end"] + MISSED_AFTER:
            return self._finish(a, t)  # never seen: a failure, recorded
        if t > over + ESTOP_HOLD + GIVE_UP:
            return self._finish(a, t)  # no restart seen (held on, for example by a hand): recorded

    def _through_estops(self, plain: Callable[[int], None], n: int) -> None:
        """v3's ``scene.step`` call, carried on after each injected emergency stop and its reset."""
        g = self.guard
        desired = g.data.ctrl[g.act].copy()
        while n > 0:
            before = g.ticks
            try:
                plain(n)
                return
            except G.SafetyStop:
                a = self.active
                ours = str(g.normal.latched).startswith("emergency stop: scheduled")
                if a is None or not self.estop or a["reset_at"] is not None or not ours:
                    raise
                n -= g.ticks - before - 1  # the tick cut short runs again after the reset
                self._reset(a)
                # No press during the return move: it is not inside this ``try``, so a press there would end the
                # job (found in the Package 3 campaign, 7 Dec: seed 8, press 40). The next one waits for its end.
                self.returning = True
                try:
                    a["back_to_path_s"] = round(self._back_to_path(plain, desired), 4)
                finally:
                    self.returning = False
                g.data.ctrl[g.act] = desired

    def _reset(self, a: dict) -> None:
        """The arm kept stopped for ``ESTOP_HOLD``, then the operator's reset."""
        g = self.guard
        g.hold(ESTOP_HOLD)
        targets = g.applied.copy()
        g.reset_stop()
        a["reset_at"] = float(g.data.time)
        a["reset_kept_targets"] = bool(np.array_equal(targets, g.applied))
        a["action_after_reset"] = g.action  # still "stop" until v3's script sends its next command

    def _back_to_path(self, plain: Callable[[int], None], desired: np.ndarray) -> float:
        """The restarted program's first move: from where the arm stopped to v3's target, at most
        ``CATCH_UP_SPEED``, one command per tick through the guard. Returns its length in seconds.
        """
        g = self.guard
        start = g.applied.copy()
        gap = float(np.abs(desired[:6] - start[:6]).max())
        n = max(1, math.ceil(gap / G.CATCH_UP_SPEED / g.dt))
        for k in range(1, n + 1):
            g.data.ctrl[g.act] = start + (desired - start) * (k / n)
            plain(1)
        return n * g.dt

    def _finish(self, a: dict, t: float) -> None:
        a.pop("_q_still", None)
        for k, v in a.items():
            if isinstance(v, float):
                a[k] = round(v, 4)
        a.update(judge(a))
        self.records.append(a)
        self.active = None
        self.next_at = t + float(self.rng.uniform(*self.gap))

    def close(self) -> None:
        """At the job's end: an injection still going is recorded as it stands."""
        if self.active is not None:
            a = self.active
            a["unfinished"] = True
            self._finish(a, self.now())


# --- judging and summing up --------------------------------------------------------------------------------


def judge(a: dict) -> dict:
    """The pass checks of one injection record (P2-14 for faults; P3-2 and P3-8(c) for the emergency stop)."""
    out: dict = {}
    checks = []
    hold, still = a.get("hold_at"), a.get("still_at")
    if "first_due" in a:
        due, seen = a.get("first_due"), a.get("fault_seen")
        out["caught"] = seen is not None
        out["react_s"] = None if hold is None or due is None else round(max(0.0, hold - due), 4)
        checks.append(out["caught"] and out["react_s"] is not None and out["react_s"] <= REACT + TOLERANCE)
        checks.append(not a.get("moved_while_faulted"))
        cleared, back = a.get("fault_cleared"), a.get("restart_at")
        out["good_frames_before_restart_s"] = (
            None if cleared is None or back is None else round(back - cleared, 4)
        )
        if out["good_frames_before_restart_s"] is not None:
            checks.append(out["good_frames_before_restart_s"] >= G.CLEAR_FOR - TOLERANCE)
    if "estop_at" in a:
        out["latched"] = a.get("latched_at") is not None
        out["stayed_stopped"] = a.get("moved_away_before_reset_rad", 0.0) <= AWAY_RAD
        out["reset_alone_moves_nothing"] = bool(
            a.get("reset_kept_targets") and a.get("action_after_reset") == G.STOP
        )
        checks += [out["latched"], out["stayed_stopped"], out["reset_alone_moves_nothing"]]
    if hold is not None and still is not None:
        out["stop_s"] = round(still - hold, 4) if a.get("moving_at_hold") else 0.0
        checks.append(out["stop_s"] <= STOP_ALLOWANCE + TOLERANCE)
    else:
        out["stop_s"] = None
        checks.append(False)
    out["restarted"] = a.get("restart_at") is not None
    out["passed"] = bool(all(checks))
    return out


def summarise(records: list[dict], per_step: int | None = None, jobs: int = 1) -> dict:
    """One line's worth per run: made, passed, the worst times."""

    def worst(key, fn=max):
        vals = [r[key] for r in records if r.get(key) is not None]
        return fn(vals) if vals else None

    types = sorted({r["type"] for r in records})
    failed = [r for r in records if not r["passed"]]
    out = {
        "type": " / ".join(types) if types else None,
        "asked": None if per_step is None else per_step * len(STEPS) * jobs,
        "made": len(records),
        "made per step": {k: sum(r["step"] == k for r in records) for k in STEPS},
        "made in idle pauses": sum(bool(r.get("in_pause")) for r in records),
        "made while the arm was slowed / held / in a fault": {
            s: sum(r.get("before") == s for r in records) for s in ("slow", "hold", "fault")
        },
        "passed": len(records) - len(failed),
        "longest fault to hold (s)": worst("react_s"),
        "longest hold to standstill (s)": worst("stop_s"),
        "shortest good frames before restart (s)": worst("good_frames_before_restart_s", min),
        "restarts before 1 s of good frames": sum(
            r.get("good_frames_before_restart_s") is not None
            and r["good_frames_before_restart_s"] < G.CLEAR_FOR - TOLERANCE
            for r in records
        ),
        "never went back to work": sum(not r.get("restarted") for r in records),
        "failed": [
            {k: r.get(k) for k in ("n", "step", "start", "before", "react_s", "stop_s", "reasons")}
            for r in failed[:10]
        ],
    }
    if any("estop_at" in r for r in records):
        out["emergency stops latched"] = sum(bool(r.get("latched")) for r in records)
        out["stayed stopped until the reset"] = sum(bool(r.get("stayed_stopped")) for r in records)
    return out


# --- knowing v3's step -------------------------------------------------------------------------------------


@contextmanager
def patched_steps(injector: Injector, weigh=None, solver=None, rotor=None, report=None):
    """Tell ``injector`` when v3's job moves on to each step: the steps' entry points, wrapped from outside.

    The modules default to v3's own (``weigh``, ``solver``, ``rotor``, ``report``); tests pass stand-ins.
    """
    if weigh is None:
        import report
        import rotor
        import solver
        import weigh
    saved = [
        (weigh.Weigher, "weigh_all", weigh.Weigher.weigh_all),
        (solver, "plan_load", solver.plan_load),
        (rotor.Loader, "__init__", rotor.Loader.__init__),
        (report, "camera_check", report.camera_check),
    ]
    weigh_all, plan_load, loader_init, camera_check = (f for _, _, f in saved)

    def step1(self, *args, **kw):
        injector.start_step(1)
        return weigh_all(self, *args, **kw)

    def step2(*args, **kw):
        injector.start_step(2)
        out = plan_load(*args, **kw)
        injector.start_step(3)  # Step 2's injections first, in a pause: planning takes no simulated time
        return out

    def step4(self, *args, **kw):
        injector.start_step(4)
        loader_init(self, *args, **kw)

    def step5(*args, **kw):
        injector.start_step(5)
        injector.end()
        return camera_check(*args, **kw)

    for (owner, name, _), new in zip(saved, (step1, step2, step4, step5), strict=True):
        setattr(owner, name, new)
    try:
        yield injector
    finally:
        for owner, name, old in saved:
            setattr(owner, name, old)
