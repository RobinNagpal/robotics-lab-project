"""One whole run with failure recovery: the pour (Step 2), watched, with the boss stepping in when a
watcher reports a problem, then the tubes put back (Step 3) into the destination rack or the check rack.

The pour is Step 2's programmed pour (pour.pour.run), written again here so that it can be stopped at any
moment and started again: it reads the level network (the pour camera) as Step 3 does, tips back when
reading + flow x 0.6 s reaches the target, settles, and tops up. While it pours, every 0.1 s, the
watchers look (phase 1: mostly the simulator's own values, see WATCHERS below). When one reports a
problem, it raises an Alarm; the boss catches it, makes it safe (tips back below the angle where balls
flow and holds still), measures, and does what its rule book (recovery.boss) says.

Phase 1 watchers, and what each stands for:

    amount       the level network (camera) and the true ball count (stands in for a perfect scale)
    grip         where the source sits in Arm B's fingers, from the simulator (a wrist-camera model later)
    lip          the lip's distance from its planned place over the opening, from the simulator
    spill        balls that fell outside both tubes, counted by the simulator (the tray stands in for a
                 leak sensor)
    camera       is the pour camera sending pictures (an all-dark picture is no picture)
    no flow      tilted all the way, and no balls arrive for 3 s
    safety stop  the failure maker says Arm B is held by a safety stop

Phase 2 watchers (``watchers="phase2"``), what a real robot has instead of the simulator's truth:

    spill        the tray camera and the trained spill network (spill.live): new balls in the tray since
                 the pour began, read every 0.2 s. Over the small-spill limit, the boss stops at once (R22)
    grip         the finger opening: the fingers 0.3 mm wider than their narrowest so far in the pour means
                 the source moved in them (R8); so does the lip moving off a second time in one pour. The
                 pour then stops, the tubes go back and the receiver goes to the check rack. A tube
                 that falls opens the fingers wide, or lets them close on nothing (R2). The tube's true
                 place is not read.
    the pour     for a medium source, the pour no longer reads the tube's true place in the fingers (no
                 cheat); large tubes still need it (docs/failure-recovery/phase-2/tube-in-fingers)
    lip          the pour camera and the lip camera, marked by the trained lip networks (lip.live), every
                 0.1 s: the lip's place from its planned place over the opening, in mm along the pour,
                 sideways and in height. The newest reading more than 3.5 mm off (along and sideways) is
                 R10. The boss makes it safe and measures again with the arm still: under 3.5 mm, go on
                 (R25); 3.5 to 5.5 mm, line up again with one move by what the cameras measured, go on;
                 over 5.5 mm, stop the pour (R26): bigger moves knocked the receiver out of Arm A's
                 fingers. The pour camera's strip (the level network's picture) follows the opening the
                 cameras found.

Still the simulator's truth in Phase 2: where the receiver's opening is when the source first moves in
(Step 2's way in). Picking again (R9) is not used in Phase 2 yet.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from carry import motion
from carry.episode import RECEIVER_ARM, SOURCE_ARM, Watch
from lab_scene import scene as lab
from lab_scene.settings import IMAGE_SIZE
from pour import pour
from pour.pour import (
    BACK_RATE,
    CONTROL,
    FIND_RATE,
    FLOW_WINDOW,
    MAX_TILT,
    MOVE_IN_TILT,
    POUR_RATE,
    REACTION,
    REGRIP_SHARE,
    REST_TILT,
    SETTLE,
    TOPUP_RATE,
    Blocked,
)
from pour.tilt import ARM, LIP_OUT, LIP_UP, Tilter

from . import boss, faults
from .boss import Alarm
from .jobsheet import JobSheet

ROOT = Path(__file__).resolve().parents[2]
STARTS = ROOT / "step-2-pour" / "data" / "starts"

# The watchers' limits, set clearly above the largest value 5 normal pours of the test scenes reached
# (medium and large tubes, nothing made to fail): turn 20.3 deg, slide 6.2 mm (the large tubes turn and
# shift in the fingers as they tip), lip 1.3 mm off its place, camera 3.9 points from the scale.
TURN_LIMIT = 30.0  # degrees the source may turn in the fingers since Step 1b left it
SLIDE_LIMIT = 0.008  # m the fingers may move along the source since Step 1b left it
MAX_LINE_UP = 0.010  # m: lining up again moves the lip at most this far; more means the grip has changed
BIG_SLIDE = 0.011  # m: slid this far, the tube is picked again without trying to line it up first
NORMAL_SLIDE = 0.0065  # m: the most a normal pour's tube slid in the fingers (6.2 mm), and a little more
FINGERS_OPEN = 0.010  # m: Arm B's pads this much further apart than when the pour began: not holding
LOST = 0.03  # m: the fingers this far from where they held the source: it is no longer held
LIP_LIMIT = 0.0035  # m the lip may be from its planned place, sideways, while pouring
SPILL_BURST = 2  # balls outside both tubes within SPILL_WINDOW: the stream is missing
SPILL_WINDOW = 1.0  # s
DARK = 3.0  # mean brightness (0-255) of the pour camera's strip below which it is "no picture"
DISAGREE_POURING = 8.0  # points between the camera and the scale while balls fall
DISAGREE_STILL = 5.0  # points, settled
NO_FLOW = 3.0  # s tilted all the way with no balls arriving
CAMERA_WAIT = 3.0  # s the boss waits for the camera to come back
FRAME = 0.1  # s between pictures (and watcher looks)
OPENING_LIMIT = 0.0003  # m: Phase 2 grip rule: the fingers this much wider than their narrowest in the pour
SPILL_EVERY = 2  # Phase 2: the tray camera is read every this many frames (0.2 s)
MEDIUM_HEIGHT = 0.17  # m: a source shorter than this is a medium tube (150 mm)
# m: Phase 2: Arm B's pads this much closer than when the pour began hold nothing (with no tube they close
# 4.75 mm; a normal pour moves them less than 1 mm)
FINGERS_CLOSED = 0.003
# Phase 2, the lip cameras. Measured 17 Dec (docs/failure-recovery/phase-2/lip-watcher): every line-up
# move of 5.4 mm or less worked; moves of 5.6 and 6.3 mm knocked the receiver out of Arm A's fingers
# (seed153, where the hands sit closest; in the live test one 5.4 mm move there did too). 5.0 mm would be
# safer but stops more pours that line up fine.
LINE_UP_LIMIT = 0.0055  # m: measured still, the lip further off than this is not lined up: the pour stops
LOOKS = 4  # pictures (0.1 s apart) to wait for before using the lip watcher's reading, the arm still


class Stop(Exception):
    """The run ends here: the boss stopped everything and calls a person."""


class Session:
    def __init__(
        self,
        start: Path,
        job: JobSheet,
        fault: faults.Fault | None = None,
        recover: bool = True,
        film: Path | None = None,
        measure_only: bool = False,
        title: str = "",
        load=None,
        watchers: str = "truth",
    ):
        from level.reader import NetReader

        self.start = start
        self.job = job
        self.recover = recover
        load = load or _load
        self.model, self.data, self.containers, self.meta = load(start)
        m, d = self.model, self.data
        self.receiver, self.source = self.meta["receiver"], self.meta["source"]
        self.rc = self.containers[self.receiver]
        self.counts, self.levels = pour.level_table(self.rc)
        self.target = int(round(np.interp(job.target_pct, self.levels, self.counts)))
        self.window = pour.window_balls(self.rc)
        self.max_balls = float(np.interp(job.max_fill_pct, self.levels, self.counts))
        self.hard_balls = float(np.interp(job.hard_max_pct, self.levels, self.counts))
        self.balls = pour.Balls(m, self.containers)
        self.log: list[tuple[float, str]] = []
        self.t0 = d.time
        self.faults = faults.Maker(m, d, fault)
        self.faults.source_id = m.body(self.source).id
        if fault is not None and fault.kind == "short_source":
            self._short_source(fault.size)
        self.balls.track(d, self.receiver, self.source)
        self.tilter = Tilter(
            m, d, self.source, self.containers[self.source].height, self.containers[self.source].radius
        )
        self.grip0 = self._grip_point()
        self.held0 = self._held_point()
        self.gap0 = self._finger_gap()
        self.actuators = lab.arm_actuator_ids(m, ARM)
        self.camera = pour.Camera(m, d, self.receiver, self.rc.height)
        self.reader = NetReader()
        self.reader.start(self.rc)
        self.watch = Watch(m, d, {"receiver": self.receiver, "source": self.source})
        self.film = None
        if film is not None:
            from .film import Film

            self.film = Film(m, film, title)
        self.rules_used: list[str] = []
        self.wall = time.time()
        self.phase = "move in"
        self.watching = False  # the watchers may stop the pour only while it pours
        self.tilt_cmd = 0.0
        self.q = None
        self.place = None
        self.place0 = None
        self.history: list[tuple[float, float]] = []
        self.spills: list[tuple[float, int]] = []
        self.camera_ok = True
        self.strip = None
        self.use_scale = False  # the camera failed: finish with the scale alone
        self.pour_rate = POUR_RATE
        self.tries = {"grip": 0, "lip": 0, "spill": 0, "camera": 0, "stop": 0}
        self.topups = 0
        self.topping = False
        self.stopped_at: float | None = None
        self.before = 0.0
        self.source_empty = False
        self.outcome = None  # "pass", "fixed", "marked: ...", "stopped: ..."
        self.marks: list[str] = []
        self.late_done = False
        self.steps = 0
        self.steps_per_frame = round(FRAME / m.opt.timestep)
        self.film_every = 1
        self.sim: dict = {}
        self.turn_limit = TURN_LIMIT
        # The largest value each watcher saw while the source was over the receiver: with
        # ``measure_only`` the watchers never stop the pour, which is how their limits were measured.
        self.measure_only = measure_only
        # Phase 2: what a real robot has instead of the truth (see the top of this file).
        self.watchers = watchers
        self.phase2 = watchers.startswith("phase2")
        self.medium = self.containers[self.source].height < MEDIUM_HEIGHT
        self.cheat = not (self.phase2 and self.medium)
        self.spill_watch = None
        self.lip_watch = None
        self.lip_reading = False  # the lip watcher reads only while the source is over the receiver
        self.gap_low: float | None = None
        self.alarms: list[tuple[float, str]] = []
        if self.phase2:
            from spill.live import SpillWatch

            self.spill_watch = SpillWatch(m, d)
            if watchers != "phase2-truelip":  # that one: the lip from the truth, to compare with (17 Dec)
                from lip.live import LipWatch

                self.lip_watch = LipWatch(m, d)
        self.stats = {
            "turned": 0.0,
            "slid_mm": 0.0,
            "lip_mm": 0.0,
            "disagree": 0.0,
            "spill_burst": 0,
            "fingers_mm": 0.0,
            "lip_seen_mm": 0.0,  # Phase 2: the largest offset the lip watcher reported (along and sideways)
            "lip_error_mm": 0.0,  # Phase 2: the lip watcher's largest error against the truth (any direction)
        }

    # ------------------------------------------------------------------ the clock

    def step(self) -> None:
        """One simulation step, with everything that watches it."""
        self.watch.step()  # mj_step, and notes what each arm touches
        self.steps += 1
        self.faults.tick(self._true_pct())
        self.faults.push()
        if self.steps % self.steps_per_frame:
            return
        image = self.camera.full(self.data)
        self._follow_receiver()
        if self.faults.active("camera_dead"):
            image = np.zeros_like(image)
        crop = self.camera.crop(image)
        self.strip = crop
        self.camera_ok = float(crop.mean()) >= DARK
        if self.lip_watch is not None and self.lip_reading and self.camera_ok:
            self.lip_watch.read(self.data, image)
        if self.camera_ok:
            self.reader.see(crop)
            if self.faults.kind == "camera_wrong" and self.faults.started is not None:
                level, flow, air = self.reader.last
                self.reader.last = (level - self.faults.fault.size, flow, air)
                self.reader.history[-1] = self.reader.last
        n = self.count()
        c = self.counts_now()
        if self.spill_watch is not None:
            if (self.steps // self.steps_per_frame) % SPILL_EVERY == 0:
                self.spill_watch.read(self.data)
            self.spills.append((self.data.time, self.spill_watch.new))
        else:
            self.spills.append((self.data.time, c["spilled"]))
        if self.film is not None and (self.steps // self.steps_per_frame) % self.film_every == 0:
            self._film(c)
        if self.watching:
            self._look(n, c)

    def _follow_receiver(self) -> None:
        """Keep the pour camera's strip on the receiver: it is cut from the whole picture where the rim is.
        Step 2 placed it once (the receiver never moved); here a failure can move it."""
        if self.lip_watch is not None and self.lip_watch.rim is not None:
            rim = self.lip_watch.rim  # Phase 2: where the cameras last saw the opening
        else:
            body = self.data.body(self.receiver)
            rim = body.xpos + body.xmat.reshape(3, 3)[:, 2] * self.rc.height
        u, v = self.camera.project(self.data, rim)
        x0 = int(np.clip(round(u) - pour.CROP_W // 2, 0, IMAGE_SIZE[0] - pour.CROP_W))
        y0 = int(np.clip(round(v) - pour.CROP_ABOVE, 0, IMAGE_SIZE[1] - pour.CROP_H))
        if abs(x0 - self.camera.x0) > 1 or abs(y0 - self.camera.y0) > 1:  # moved, not the balls' shaking
            self.camera.x0, self.camera.y0 = x0, y0

    def say(self, message: str) -> None:
        self.log.append((round(self.data.time - self.t0, 2), message))

    def rule(self, rule_id: str, seen: str = "") -> None:
        self.rules_used.append(rule_id)
        self.say(f"{boss.text(rule_id, getattr(self, 'phase2', False))}" + (f"  [{seen}]" if seen else ""))

    # ------------------------------------------------------------------ the watchers

    def counts_now(self) -> dict:
        """The pour's balls: in the receiver, the source, the air, spilled (tray or table), and the waste
        beaker (poured off on purpose: not a spill)."""
        c = self.balls.count(self.data, self.receiver, self.source)
        try:
            from . import scene

            waste = int((scene.in_waste(self.data, self.balls.ids) & self.balls.mine).sum())
        except ImportError:
            waste = 0
        c["waste"] = waste
        c["spilled"] = max(0, c["spilled"] - waste)
        return c

    def count(self) -> int:
        """The scale: balls in the receiver (the simulator's true count)."""
        return self.balls.count(self.data, self.receiver, self.source)["receiver"]

    def pct(self, n: float) -> float:
        return float(np.interp(n, self.counts, self.levels))

    def _true_pct(self) -> float:
        if self.steps % 10:
            return getattr(self, "_pct_cache", 0.0)
        self._pct_cache = self.pct(self.count())
        return self._pct_cache

    def _grip_point(self) -> np.ndarray:
        """Where Arm B's pinch point is, in the source's own frame (it moves if the tube slides)."""
        body = self.data.body(self.source)
        site = self.data.site_xpos[self.tilter.site]
        return body.xmat.reshape(3, 3).T @ (site - body.xpos)

    def _finger_gap(self) -> float:
        """How far apart Arm B's finger pads are (m): a real gripper reports this too."""
        m, d = self.model, self.data
        left = d.xpos[m.body("arm1/gripper/left_pad").id]
        right = d.xpos[m.body("arm1/gripper/right_pad").id]
        return float(np.linalg.norm(left - right))

    def _held_point(self) -> np.ndarray:
        """Where Arm A's pinch point is, in the receiver's own frame."""
        body = self.data.body(self.receiver)
        site = self.data.site(lab.pinch_site(RECEIVER_ARM)).xpos
        return body.xmat.reshape(3, 3).T @ (site - body.xpos)

    def grip(self) -> tuple[float, float]:
        """How far the source has turned (degrees) and slid along its own length (m) in Arm B's fingers
        since Step 1b. (Only along its length: turning alone also moves the pinch point a little.)"""
        moved = self._grip_point() - self.grip0
        return self.tilter.turned(self.data, self.source), float(abs(moved[2]))

    def lost(self) -> float:
        """How far Arm B's pinch point is from where it held the source, any direction (m)."""
        return float(np.linalg.norm(self._grip_point() - self.grip0))

    def lip_off(self) -> float:
        """How far the lip is, sideways, from its planned place over the receiver's opening now (m): in
        Phase 2 as the lip watcher sees it, otherwise the truth."""
        if self.lip_watch is not None:
            return self.lip_watch.flat if self.lip_watch.ready else 0.0
        return self.lip_off_true()

    def _lip_true(self) -> np.ndarray:
        """The lip's true offset from its planned place (m: along the pour, sideways, height)."""
        body = self.data.body(self.receiver)
        rim = body.xpos + body.xmat.reshape(3, 3)[:, 2] * self.rc.height
        return self.tilter.lip(self.data, self.source) - rim - [LIP_OUT, 0.0, LIP_UP]

    def lip_off_true(self) -> float:
        body = self.data.body(self.receiver)
        rim = body.xpos + body.xmat.reshape(3, 3)[:, 2] * self.rc.height
        planned = rim + [LIP_OUT, 0.0, LIP_UP]
        lip = self.tilter.lip(self.data, self.source)
        return float(np.linalg.norm((lip - planned)[:2]))

    def _look(self, n: int, c: dict) -> None:
        """The watchers, every 0.1 s while the source is over the receiver."""
        turned, slid = self.grip()
        st = self.stats
        st["turned"] = max(st["turned"], turned)
        st["fingers_mm"] = max(st["fingers_mm"], (self._finger_gap() - self.gap0) * 1000)
        st["slid_mm"] = max(st["slid_mm"], slid * 1000)
        if self.tilt_cmd >= 80.0:
            st["lip_mm"] = max(st["lip_mm"], self.lip_off_true() * 1000)
            if self.lip_watch is not None and self.lip_watch.ready:
                st["lip_seen_mm"] = max(st["lip_seen_mm"], self.lip_watch.flat * 1000)
                err = np.abs(self.lip_watch.offset - self._lip_true()).max()
                st["lip_error_mm"] = max(st["lip_error_mm"], float(err) * 1000)
        if self.camera_ok and n > 3:
            st["disagree"] = max(st["disagree"], abs(self.reader.level - self.pct(n)))
        recent0 = [s for t, s in self.spills if t >= self.data.time - SPILL_WINDOW]
        st["spill_burst"] = max(st["spill_burst"], recent0[-1] - recent0[0] if recent0 else 0)
        if self.measure_only:
            return
        if self._finger_gap() > self.gap0 + FINGERS_OPEN:
            raise Alarm("R2", f"Arm B's fingers opened {(self._finger_gap() - self.gap0) * 1000:.0f} mm")
        if self.phase2 and self._finger_gap() < self.gap0 - FINGERS_CLOSED:
            # The tube slid out of the fingers: they close on nothing (the gripper reports this too).
            raise Alarm(
                "R2", f"Arm B's fingers closed {(self.gap0 - self._finger_gap()) * 1000:.0f} mm: nothing held"
            )
        if self.phase2:
            return self._look_phase2(n)
        if self.lost() > LOST:
            raise Alarm("R2", f"Arm B's fingers {self.lost() * 1000:.0f} mm from where they held the source")
        held = float(np.linalg.norm(self._held_point() - self.held0))
        if held > LOST:
            raise Alarm("R2", f"Arm A's fingers {held * 1000:.0f} mm from where they held the receiver")
        if not self.camera_ok and not self.use_scale:
            raise Alarm("R3", "the pour camera's picture is dark")
        if turned > self.turn_limit or slid > SLIDE_LIMIT:
            raise Alarm("R8", f"turned {turned:.0f} deg, slid {slid * 1000:.1f} mm")
        if self.tilt_cmd >= 80.0 and self.lip_off() > LIP_LIMIT:
            raise Alarm("R10", f"lip {self.lip_off() * 1000:.1f} mm off its place")
        recent = [s for t, s in self.spills if t >= self.data.time - SPILL_WINDOW]
        if recent and recent[-1] - recent[0] >= SPILL_BURST:
            raise Alarm("R11", f"{recent[-1] - recent[0]} balls fell outside in the last second")
        if n >= self.max_balls:
            raise Alarm("R12", f"{self.pct(n):.0f}% full")
        if self.camera_ok and not self.use_scale and n > 3:
            gap = abs(self.reader.level - self.pct(n))
            if gap > DISAGREE_POURING:
                raise Alarm("R6", f"camera {self.reader.level:.0f}%, scale {self.pct(n):.0f}%")

    def _look_phase2(self, n: int) -> None:
        """Phase 2's watchers: what the robot feels and sees, no truth about the tube or the spill."""
        gap = self._finger_gap()
        self.gap_low = gap if self.gap_low is None else min(self.gap_low, gap)
        if gap - self.gap_low > OPENING_LIMIT:
            raise Alarm("R8", f"fingers {(gap - self.gap_low) * 1000:.2f} mm wider: the source moved in them")
        if not self.camera_ok and not self.use_scale:
            raise Alarm("R3", "the pour camera's picture is dark")
        if self.lip_watch is None:  # phase2-truelip: the truth, as before the lip watcher
            if self.tilt_cmd >= 80.0 and self.lip_off() > LIP_LIMIT:
                raise Alarm("R10", f"lip {self.lip_off() * 1000:.1f} mm off its place")
        elif self.tilt_cmd >= 80.0 and self.lip_watch.latest > LIP_LIMIT:  # the newest reading: no delay
            along, side, _ = self.lip_watch.readings[-1] * 1000
            seen = f"{self.lip_watch.latest * 1000:.1f} mm off (along {along:.1f}, sideways {side:.1f})"
            raise Alarm("R10", f"cameras: lip {seen}")
        new = self.spill_watch.new
        if new * self.reader.per_ball > self.job.small_spill_pct:
            pct = new * self.reader.per_ball
            raise Alarm("R22", f"tray camera: {new} new balls in the tray ({pct:.1f}%)")
        recent = [s for t, s in self.spills if t >= self.data.time - SPILL_WINDOW]
        if recent and recent[-1] - recent[0] >= SPILL_BURST:
            raise Alarm("R11", f"tray camera: {recent[-1] - recent[0]} balls fell in the last second")
        if n >= self.max_balls:
            raise Alarm("R12", f"{self.pct(n):.0f}% full")
        if self.camera_ok and not self.use_scale and n > 3:
            gap_pct = abs(self.reader.level - self.pct(n))
            if gap_pct > DISAGREE_POURING:
                raise Alarm("R6", f"camera {self.reader.level:.0f}%, scale {self.pct(n):.0f}%")

    def spilled(self) -> int:
        """Balls spilled in this pour, as the boss knows it: the tray camera (Phase 2) or the truth."""
        if self.spill_watch is not None:
            return self.spill_watch.new
        c = self.counts_now()
        return c["spilled"] + c["air"]

    # ------------------------------------------------------------------ the pour's moves

    def _command(self) -> None:
        """Arm B's joints for the tilt and lip place now. Held still while the safety stop holds it."""
        place = self.place
        if self.faults.active("push_lip"):
            place = place + [0.0, self.faults.fault.size, 0.0]
        if self.cheat:  # the tube's true place in the fingers (not in Phase 2 for a medium tube)
            self.tilter.regrip(self.data, self.source, REGRIP_SHARE)
        q_new, miss = self.tilter.solve(self.data, self.tilt_cmd, place, self.q, iterations=20)
        if miss > 2e-3:
            raise Blocked(f"Arm B cannot reach tilt {self.tilt_cmd:.1f}")
        self.q = q_new
        self.data.ctrl[self.actuators] = self.q

    def tip_to(self, goal: float, rate: float, phase: str, until=None) -> bool:
        """Tip at ``rate`` towards ``goal``; stop early when ``until()`` says so (then True)."""
        self.phase = phase
        steps = round(CONTROL / self.model.opt.timestep)
        while True:
            if self.faults.active("arm_stop"):
                self._safety_stop()
                continue
            if until is not None and until():
                return True
            if abs(goal - self.tilt_cmd) < 1e-6:
                return False
            if self.faults.active("rush") and goal > self.tilt_cmd:
                rate = max(rate, self.faults.fault.size)
            self.tilt_cmd += float(np.clip(goal - self.tilt_cmd, -rate * CONTROL, rate * CONTROL))
            self._command()
            for _ in range(steps):
                self.step()
            self.history.append((self.data.time, self.reading()))

    def _safety_stop(self) -> None:
        """Arm B is held where it is (its joints keep their last targets) until the stop is released."""
        if self.tries["stop"] == 0 or self.log[-1][1].find("R1") < 0:
            self.rule("R1", f"held at {self.tilt_cmd:.0f} deg")
        self.tries["stop"] += 1
        watching, self.watching = self.watching, False
        while self.faults.active("arm_stop"):
            self.step()
        self.watching = watching
        raise Alarm("R1", "the safety stop was released")

    def settle(self, seconds: float = SETTLE) -> None:
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.step()

    def scale_reads(self) -> bool:
        """The pour reads the scale: when the camera failed, and (with recovery) for every top-up, where a
        ball or two matters and the scale is the more exact of the two once the receiver is still."""
        return self.use_scale or (self.recover and self.topping)

    def reading(self) -> float:
        """Balls in the receiver as the pour reads them: the level network, or the scale."""
        if self.scale_reads():
            return float(self.count())
        return self.reader.balls

    def flow(self) -> float:
        if not self.scale_reads():
            return self.reader.flow_balls
        if len(self.history) < 2:
            return 0.0
        t_now, n_now = self.history[-1]
        old = [h for h in self.history if h[0] >= t_now - FLOW_WINDOW]
        return (n_now - old[0][1]) / max(t_now - old[0][0], CONTROL)

    def arrived(self) -> bool:
        if self.topping:
            return True
        if self.use_scale:
            return bool(self.history) and self.history[-1][1] > self.before
        return self.reader.level >= pour.ARRIVED_PCT

    def enough(self) -> bool:
        if not self.history:
            return False
        n = self.history[-1][1]
        want = n + self.flow() * REACTION >= self.target
        if self.faults.kind == "late_stop" and not self.late_done:
            if want and self.faults.started is None:
                self.faults.start_now()
                self.say(f"failure made: the stop comes {self.faults.fault.seconds:.1f} s late")
            if self.faults.started is not None:
                if self.data.time - self.faults.started < self.faults.fault.seconds:
                    return False
                self.late_done = True
                self.faults.ended = self.data.time
        return want

    def no_flow(self) -> bool:
        """Tilted all the way, and nothing has arrived for NO_FLOW seconds."""
        if self.tilt_cmd < MAX_TILT - 0.5:
            self._flat_since = None
            return False
        n = self.count()
        if getattr(self, "_flat_since", None) is None or n > self._flat_n:
            self._flat_since, self._flat_n = self.data.time, n
            return False
        return self.data.time - self._flat_since > NO_FLOW

    def move_in(self) -> None:
        self.phase = "move in"
        # Step 2's way in; after a re-pick the lip comes in a few mm higher if Step 2's height would
        # touch Arm A's fingers (the new hold sits a little lower on the tube: recovery.repick).
        from .repick import move_in

        path_q, place, raised = move_in(self.tilter, self.data, self.source, self.receiver, self.rc.height)
        if raised:
            self.say(f"way in raised {raised * 1000:.0f} mm to keep clear of Arm A")
        self.sim["move_in"] = [self.data.qpos[self.tilter.joints].copy(), *path_q]
        for _ in motion.follow(self.model, self.data, ARM, path_q, speed=0.08):
            self.step()
        self.tilt_cmd = MOVE_IN_TILT
        self.q = self.data.ctrl[self.actuators].copy()
        self.place = self.place0 = place
        self.gap_low = None
        self.lip_reading = True
        self.say("in position")

    def make_safe(self) -> None:
        """Tip back below where balls flow (70 degrees) at once, then hold still for 1 s."""
        self.watching = False
        if self.tilt_cmd > REST_TILT:
            try:
                self.tip_to(REST_TILT, BACK_RATE, "make safe")
            except Blocked as e:
                self.say(f"could not tip back ({e}): holding still")
        self.phase = "hold"
        self.settle()
        self.say("made safe: tipped back to 70 deg, holding still")

    def line_up(self) -> None:
        """Move the lip to its planned place over the opening as it is now, at the rest tilt."""
        if self.lip_watch is not None:
            return self._line_up_seen(self._lip_still())
        body = self.data.body(self.receiver)
        rim = body.xpos + body.xmat.reshape(3, 3)[:, 2] * self.rc.height
        new = rim + [LIP_OUT, 0.0, LIP_UP]
        self.tilter.regrip(self.data, self.source, 1.0)  # measure where the tube sits in the fingers now
        start = self.tilter.lip(self.data, self.source)
        if np.linalg.norm(new - start) > MAX_LINE_UP:
            raise Blocked(f"lining up would move the lip {np.linalg.norm(new - start) * 1000:.0f} mm")
        n = max(2, math.ceil(np.linalg.norm(new - start) / 0.001))
        q = self.data.qpos[self.tilter.joints].copy()
        path = []
        for i in range(1, n + 1):
            lip = start + (new - start) * i / n
            q, miss = self.tilter.solve(self.data, self.tilt_cmd, lip, q)
            if miss > 2e-3:
                raise Blocked("Arm B cannot line up again")
            path.append(q)
        self.phase = "line up"
        for _ in motion.follow(self.model, self.data, ARM, path, speed=0.03):
            self.step()
        self.q = self.data.ctrl[self.actuators].copy()
        self.place = new
        self.say(f"lined up again: lip moved {np.linalg.norm(new - start) * 1000:.1f} mm")

    def _lip_still(self) -> np.ndarray:
        """Phase 2: the lip's offset (m), measured by the cameras with the arm still."""
        self.lip_watch.reset()
        self.settle(LOOKS * FRAME)
        return self.lip_watch.offset

    def _line_up_seen(self, off: np.ndarray) -> None:
        """Phase 2: one move, the lip back by the offset the cameras measured (measuring and moving again
        made it worse: each move turns the tube a little in the fingers)."""
        if np.linalg.norm(off) > MAX_LINE_UP:
            raise Blocked(
                f"the cameras see the lip {np.linalg.norm(off) * 1000:.0f} mm off: too far to line up"
            )
        new = self.place - off
        q = self.data.qpos[self.tilter.joints].copy()
        path = []
        for target in _steps(self.place, new):
            q, miss = self.tilter.solve(self.data, self.tilt_cmd, target, q)
            if miss > 2e-3:
                raise Blocked("Arm B cannot line up again")
            path.append(q)
        self.phase = "line up"
        for _ in motion.follow(self.model, self.data, ARM, path, speed=0.03):
            self.step()
        self.q = self.data.ctrl[self.actuators].copy()
        self.place = new
        left = float(np.linalg.norm(self._lip_still())) * 1000
        self.say(
            f"lined up again (cameras): lip moved {np.linalg.norm(off) * 1000:.1f} mm, now {left:.1f} mm off"
        )

    # ------------------------------------------------------------------ the pour, with the boss

    def pour(self) -> None:
        """Pour to the target, with top-ups; the boss handles every alarm on the way."""
        self.move_in()
        self._pour_loop()

    def _pour_loop(self) -> None:
        while True:
            try:
                self._pour_round()
            except Alarm as a:
                if not self.recover:
                    self.say(f"seen, no recovery: {a}")
                    self.rules_used.append(f"({a.rule})")
                    self._ignore(a)
                    continue
                try:
                    if self._handle(a):
                        continue
                except Blocked as e:
                    # A fix itself was blocked (Arm B cannot reach the next tilt with the grip it has now).
                    self.make_safe()
                    if self.tries["grip"] < 2:
                        self.rule("R23", str(e))
                        self.tries["grip"] = 2
                        self.rule("R9", "the grip no longer reaches the pour")
                        if self._repick():
                            continue
                    else:
                        self.rule("R23", str(e))
                        self.marks.append("an arm could not reach")
                return
            except Blocked as e:
                if self.recover:
                    self.make_safe()
                self.rule("R23", str(e))
                self.marks.append("an arm could not reach")
                return
            # Settled after a round: the check.
            try:
                if not self._check_round():
                    return
            except Blocked as e:
                self.rule("R23", str(e))
                self.marks.append("an arm could not reach")
                return

    def _ignore(self, a: Alarm) -> None:
        """Without recovery the watchers only write what they saw; the pour goes on as Step 2's would."""
        self.watching = False
        self._ignored = getattr(self, "_ignored", set()) | {a.rule}
        if a.rule == "R2":
            raise Stop("the source fell")

    def _pour_round(self) -> None:
        self.watching = self.recover or not getattr(self, "_ignored", set())
        if not self.arrived():
            self.tip_to(MAX_TILT, FIND_RATE, "find flow", until=lambda: self.arrived() or self.enough())
        if not self.enough():
            done = self.tip_to(
                MAX_TILT, self.pour_rate, "pour", until=lambda: self.enough() or self.no_flow()
            )
            if (not done or self.no_flow()) and self.recover:
                raise Alarm("R13", "no balls arrive")
        self.stopped_at = self.tilt_cmd
        self.say(f"tip back from {self.tilt_cmd:.1f} deg")
        self.watching = False
        self.tip_to(REST_TILT, BACK_RATE, "tip back")
        self.phase = "settle"
        self.settle()

    def _check_round(self) -> bool:
        """After a round: True to pour again (a top-up), False when the pour is over."""
        n = self.count()
        read = self.reader.settled_balls() if not self.use_scale else n
        if self.recover and not self.use_scale and abs(self.pct(read) - self.pct(n)) > DISAGREE_STILL:
            return self._handle(
                Alarm("R6", f"settled: camera {self.pct(read):.0f}%, scale {self.pct(n):.0f}%")
            )
        if self.recover:
            # Balls still falling when the pour tipped back land after the watchers stopped looking: count
            # the spill now, before any top-up. A big one ends the pour (the check then stops the run).
            spill = self.spilled()
            if spill * self.reader.per_ball > self.job.small_spill_pct:
                self.say(f"{spill} balls spilled: no top-up")
                return False
        short = self.target - (n if self.recover else read)
        if short > self.window and not self.source_empty and self.topups < self.job.topups:
            self.topups += 1
            if self.recover:
                self.rule("R16", f"{short:.0f} balls short")
            else:
                self.say(f"top up: {short:.0f} short")
            self._topup_from_rest()
            return True
        return False

    def _topup_from_rest(self) -> None:
        self.phase = "top up"
        self.tip_to((self.stopped_at or 88.0) - 2.0, TOPUP_RATE, "top up")
        self.topping = True
        n = self.reading()
        self.history.clear()
        self.history.append((self.data.time, n))
        self.before = n - 1

    def _handle(self, a: Alarm) -> bool:
        """The boss: make it safe, then the rule for this alarm. True to go on pouring, False when done."""
        if a.rule == "R2":  # a tube is gone: there is nothing to tip back
            self.rule(a.rule, a.seen)
            self._stop_everything("a tube fell out of the fingers")
        self.make_safe()
        return self._handle_after_safe(a)

    def _handle_after_safe(self, a: Alarm) -> bool:
        self.rule(a.rule, a.seen)
        if a.rule == "R2":
            self._stop_everything("the source fell out of Arm B's fingers")
        if a.rule == "R1":
            return self._go_on()
        if a.rule == "R3":
            return self._camera_dead()
        if a.rule == "R6":
            self.settle(1.0)
            n = self.count()
            gap = abs(self.reader.settled_level() - self.pct(n))
            if gap > DISAGREE_STILL:
                self.rule("R7", f"camera {self.reader.settled_level():.0f}%, scale {self.pct(n):.0f}%")
                self.marks.append("amount unknown")
                return False
            return self._go_on()
        if a.rule == "R22":  # Phase 2: a big spill, seen live by the tray camera
            self.marks.append("big spill: a person must clean it")
            self.stop_after_put_back = True
            return False
        if a.rule == "R8" and self.phase2:
            # The robot cannot measure where the tube sits now, so it cannot line it up again. Picking it
            # again (R9) does not work yet without the shortcut: the new hold is low on the tube, and the
            # pour after it lost the receiver in both tries (16 Dec). So: stop the pour, put both tubes
            # back, the receiver goes to the check rack.
            self.rule("R14", "the source moved in the fingers: the pour stops")
            self.marks.append("the source moved in the fingers")
            return False
        if a.rule == "R8":
            self.tries["grip"] += 1
            slid = self.grip()[1] > BIG_SLIDE
            if self.tries["grip"] == 1 and slid:
                # Slid far along the fingers: the tube hangs lower. Pick it again at once.
                self.tries["grip"] = 2
                self.say(f"slid more than {BIG_SLIDE * 1000:.0f} mm: it must be picked again")
            elif self.tries["grip"] == 1 and not self._clear_at_pour_tilt():
                # Held as it is now, the tube or Arm B's hand would touch Arm A's while tipping.
                self.tries["grip"] = 2
                self.say("held like this, it would touch Arm A when tipped: it must be picked again")
            if self.tries["grip"] == 1:
                self.settle(1.0)  # let the tube stop moving in the fingers
                self.grip0 = self._grip_point()  # the new hold is the one to watch from now on
                # The tube now sits turned in the fingers: watch for more turning from here.
                self.turn_limit = max(TURN_LIMIT, self.tilter.turned(self.data, self.source) + 10.0)
                self.line_up()
                return self._go_on()
            if self.tries["grip"] == 2:
                self.rule("R9")
                return self._repick()
            self.rule("R14", "the grip failed again")
            self.marks.append("grip kept failing")
            return False
        if a.rule in ("R10", "R11") and self.phase2 and self.tries["lip"] >= 1:
            # Phase 2 cannot measure a slide. The lip moving off again after lining up means the source is
            # moving in the fingers: a grip problem.
            return self._handle_after_safe(
                Alarm("R8", "the lip moved off again: the source moves in the fingers")
            )
        if a.rule in ("R10", "R11") and self.lip_watch is not None:
            # Phase 2, the lip cameras: measure with the arm still, then one of three bands.
            self.tries["lip"] += 1
            off = self._lip_still()
            if np.linalg.norm(off[:2]) <= LIP_LIMIT:
                self.rule("R25", f"cameras, still: {np.linalg.norm(off[:2]) * 1000:.1f} mm")
                return self._go_on()
            if np.linalg.norm(off) > LINE_UP_LIMIT:
                self.rule("R26", f"cameras, still: {np.linalg.norm(off) * 1000:.1f} mm off")
                self.marks.append("the lip moved too far off to line up")
                return False
            self._line_up_seen(off)
            return self._go_on()
        if a.rule in ("R10", "R11") and not self.phase2 and self.grip()[1] > NORMAL_SLIDE:
            # The lip moved because the tube is sliding in the fingers: that is a grip problem.
            return self._handle_after_safe(Alarm("R8", f"slid {self.grip()[1] * 1000:.1f} mm"))
        if a.rule in ("R10", "R11"):
            self.tries["lip"] += 1
            if self.tries["lip"] > self.job.tries:
                self.rule("R14", "lined up too often")
                self.marks.append("lip kept moving off")
                return False
            self.line_up()
            return self._go_on()
        if a.rule == "R12":
            return False  # the check after the pour decides
        if a.rule == "R13":
            self.source_empty = True
            return False
        self.rule("R24", str(a))
        self._stop_everything(str(a))
        return False

    def _clear_at_pour_tilt(self) -> bool:
        """With the grip as it is now, would Arm B or the source touch Arm A or the receiver while pouring?"""
        self.tilter.regrip(self.data, self.source, 1.0)
        q = self.data.qpos[self.tilter.joints].copy()
        for tilt in (85.0, 95.0, 105.0):
            q, miss = self.tilter.solve(self.data, tilt, self.place, q)
            if miss > 2e-3 or self.tilter.clashes(
                self.data, q, tilt, self.place, self.source, ("arm2", self.receiver)
            ):
                return False
        return True

    def _go_on(self) -> bool:
        """After a fix: pour the rest as a top-up, or stop if it is already enough."""
        n = self.count()
        if n >= self.target - self.window:
            return False
        self.stopped_at = self.stopped_at or self._flow_angle()
        self._topup_from_rest()
        return True

    def _flow_angle(self) -> float:
        """Where balls started to flow in this pour (found in the log), or a usual angle."""
        for _, m in self.log:
            if m.startswith("tip back from"):
                return float(m.split()[3])
        return 88.0

    def _camera_dead(self) -> bool:
        waited = 0.0
        while waited < CAMERA_WAIT and not self.camera_ok:
            self.settle(0.1)
            waited += 0.1
        if self.camera_ok:
            self.settle(0.6)  # a few fresh pictures to read from
            self.rule("R4", f"back after {waited:.1f} s")
            return (
                self._handle(Alarm("R6", "after the camera came back"))
                if abs(self.reader.settled_level() - self.pct(self.count())) > DISAGREE_STILL
                else self._go_on()
            )
        self.rule("R5")
        self.use_scale = True
        self.pour_rate = POUR_RATE * 0.5
        return self._go_on()

    def _repick(self) -> bool:
        try:
            from .repick import again
        except ImportError:
            self.rule("R14", "picking again is not built yet")
            self.marks.append("grip failed")
            return False
        self.sim.update(self._sim())
        report = again(self.sim, self.seen, self.step)
        self.say(f"picked again: {report.get('ok', report)}")
        if not report.get("ok", False):
            self.rule("R24", f"picking again failed at {report.get('stage')}: {report.get('failure')}")
            self._stop_everything("the source could not be picked again")
        self.tilter = self.sim["tilter"]
        self.grip0 = self._grip_point()
        self.gap0 = self._finger_gap()  # the new hold
        self.gap_low = None
        self.move_in()
        self.topping = False
        self.before = self.count()
        self.history.clear()
        return True

    def _stop_everything(self, why: str) -> None:
        """Arm B opens its hand and moves up and away; Arm A holds the receiver still. A person is called."""
        from putback.upright import Mover

        self.watching = False
        d = self.data
        if self._finger_gap() < self.gap0 + FINGERS_OPEN:
            # The fingers are still closed: whatever they hold, they keep holding, and wait for a person.
            # (Opening them would drop a tube that moved in the fingers but is still held.)
            self.say("Arm B still holds the source: holding still")
            self.settle(1.0)
            raise Stop(why)
        d.ctrl[lab.gripper_actuator_id(self.model, SOURCE_ARM)] = 0.0
        mover = Mover(self.model, SOURCE_ARM)
        try:
            up = mover.hand_line(d, d.site_xpos[mover.site] + np.array([0.08, 0.0, 0.10]))
            for _ in motion.follow(self.model, d, SOURCE_ARM, up, speed=0.05):
                self.step()
        except motion.Blocked:
            pass
        self.settle(1.0)
        raise Stop(why)

    # ------------------------------------------------------------------ after the pour

    def check(self) -> str:
        """The check after the pour (job sheet): where the receiver goes, or stop. Returns the rack."""
        n = self.count()
        spill = self.spilled()
        spill_pct = spill * self.reader.per_ball
        if not self.recover:
            return "destination_rack"
        if self.marks:
            return "check_rack"
        if n > self.hard_balls:
            self.rule("R20", f"{self.pct(n):.0f}% full")
            raise Stop("over the hard maximum")
        if spill and (not self.job.harmless or spill_pct > self.job.small_spill_pct):
            self.rule("R22", f"{spill} balls spilled ({spill_pct:.1f}%)")
            self.marks.append("big spill: a person must clean it")
            self.stop_after_put_back = True
            return "check_rack"
        if spill:
            self.rule("R21", f"{spill} balls spilled ({spill_pct:.1f}%)")
        if n > self.target + self.window:
            if self.job.pour_off:
                self.rule("R18", f"{self.pct(n):.1f}% full, target {self.job.target_pct:.0f}%")
                if self._pour_off() or self.count() < self.target - self.window:
                    n = self.count()
                    if n < self.target - self.window and not self.marks:
                        # Poured off a little too much: Arm B comes back in and tops up, as after a pour.
                        self.rule("R16", f"{self.pct(n):.1f}% after pouring off")
                        self.move_in()
                        self.topping, self.before = False, n
                        self.history.clear()
                        self._pour_loop()
                        n = self.count()
                    if abs(n - self.target) <= self.window:
                        self.rule("R15", f"{self.pct(n):.1f}% after pouring off")
                        return "destination_rack"
            self.rule("R19", f"{self.pct(self.count()):.1f}% full")
            self.marks.append("too much")
            return "check_rack"
        if n < self.target - self.window:
            self.rule("R17", f"{self.pct(n):.1f}% full")
            self.marks.append("too little")
            return "check_rack"
        self.rule("R15", f"{self.pct(n):.1f}% full")
        return "destination_rack"

    def _pour_off(self) -> bool:
        try:
            from .pour_off import pour_off
        except ImportError:
            self.say("pouring off is not built yet")
            return False
        self.sim.update(self._sim())
        report = pour_off(self.sim, self.target, self.window, self.step)
        self.tilt_cmd = self.sim.get("tilt", self.tilt_cmd)  # Arm B went back to where Step 1b left it
        keys = ("ok", "failure", "rounds", "removed", "into_waste", "final_count", "receiver_back_mm")
        said = [f"{k} {report.get(k)}" for k in keys if report.get(k) is not None]
        self.say("poured off: " + ", ".join(said))
        return bool(report.get("ok"))

    def _sim(self) -> dict:
        # "move_in" (Arm B's way in) is kept in self.sim by move_in() and by the skills that move Arm B.
        return {
            "model": self.model,
            "data": self.data,
            "containers": self.containers,
            "meta": self.meta,
            "balls": self.balls,
            "tilter": self.tilter,
            "place": self.place,
            "tilt": self.tilt_cmd,
        }

    def _short_source(self, share: float) -> None:
        """Before the pour: the source keeps only ``share`` of what the target needs; the rest of its balls
        are set down in the waste beaker (stands in for a source that was never filled enough)."""
        from . import scene

        need = self.target
        keep = int(share * need) + 8  # about 8 balls stay in a tipped-out source
        x, y = scene.WASTE_XY
        r = scene.WASTE_RADIUS - 0.006

        def park(i: int) -> np.ndarray:
            per_row = int(2 * r / 0.0075)
            per_layer = per_row * per_row
            layer, k = divmod(i, per_layer)
            a, b = divmod(k, per_row)
            p = np.array([x - r + 0.004 + 0.0075 * a, y - r + 0.004 + 0.0075 * b, 0.012 + 0.0075 * layer])
            return p

        taken = faults.short_source(self.model, self.data, self.balls, self.source, keep, park)
        self.say(f"failure made: {taken} balls taken out of the source before the pour")

    # ------------------------------------------------------------------ the video

    def _film(self, c: dict) -> None:
        n = c["receiver"]
        status = f"t={self.data.time - self.t0:.0f}s  {self.phase}  |  scale {self.pct(n):.1f}%"
        if not self.phase.startswith("put back") and self.phase != "done":
            status += f"  camera {self.reader.level:.1f}%" if self.camera_ok else "  camera: NO PICTURE"
        status += f"  |  target {self.job.target_pct:.0f}%  |  spilled {c['spilled']}"
        if self.spill_watch is not None:
            status += f" (tray camera: {self.spill_watch.new} new)"
        alert = ""
        if self.faults.started is not None and self.faults.ended is None:
            alert = f"FAILURE MADE: {self.faults.kind}"
        elif self.faults.kind == "jump_receiver" and self.faults.started is not None:
            alert = "FAILURE MADE: receiver jumped" if self.data.time - self.faults.started < 3 else ""
        lines = [f"{t:5.1f}s  {m}" for t, m in self.log]
        tray = self.spill_watch.picture if self.spill_watch is not None else None
        lip = self.lip_watch.picture if self.lip_watch is not None and self.lip_reading else None
        if lip is not None and self.lip_watch.ready:
            along, side, height = self.lip_watch.offset * 1000
            status += f"  |  lip off: {along:+.1f} / {side:+.1f} / {height:+.1f} mm"
        if getattr(self, "check_picture", None) is not None:  # the put-back check's overhead picture
            lip = self.check_picture
        self.film.frame(self.data, self.strip, status, lines, alert, tray=tray, lip=lip)

    # ------------------------------------------------------------------ the whole run

    def run(self) -> dict:
        from carry.perceive import Perception
        from putback.workflow import step0

        self.seen = step0(self.meta["seed"], self.source, Perception())
        rack = None
        stopped = None
        self.stop_after_put_back = False
        try:
            try:
                self.pour()
            finally:
                self.watching = False
            rack = self.check()
            self.film_every = 3  # the put back is long: a third of the pictures
            put = self.put_back(rack)
            if self.phase2:  # Phase 2: the overhead camera checks where the tubes stand (placed)
                stopped = self.check_put_back(put)
            if self.stop_after_put_back:
                stopped = "big spill" + (f"; {stopped}" if stopped else "")
        except Stop as e:
            stopped = str(e)
            put = {"failure": "stopped"}
        except Blocked as e:
            stopped = f"blocked: {e}"
            put = {"failure": str(e)}
        result = self.result(rack, stopped, put)
        if self.film is not None:
            # 1 s at the end; 3 s when the put-back check's picture is shown (Phase 2)
            for _ in range(45 if getattr(self, "check_picture", None) is not None else 15):
                self._film(self.counts_now())
            self.film.close()
        return result

    def check_put_back(self, put: dict) -> str | None:
        """Phase 2: one overhead picture once both arms are home; R28 if a tube is not where it should be."""
        from placed.live import PutCheck

        check = PutCheck()
        put["check"] = result = check.run(self)
        self.check_picture = check.picture()
        if result["ok"]:
            self.say("put-back check: every tube stands where it should")
            return None
        self.rule("R28", "; ".join(result["problems"]))
        self.marks.append("put-back check failed")
        return "put-back check: " + "; ".join(result["problems"])

    def put_back(self, rack: str) -> dict:
        from .putaway import put_back

        self.lip_reading = False
        if self.lip_watch is not None:
            # The cameras' last place for the opening is stale once the receiver is carried away. Nothing
            # reads the pour camera after the pour: the strip only follows the receiver for the video.
            self.lip_watch.rim = None
        self.sim.update(self._sim())
        self.sim.setdefault("move_in", [])
        return put_back(self, rack)

    def result(self, rack, stopped, put) -> dict:
        n = self.count()
        c = self.counts_now()
        if not self.recover:
            # No recovery: only the end counts, as Step 3 graded it.
            if stopped:
                outcome = f"failed: {stopped}"
            elif abs(n - self.target) > self.window:
                outcome = f"failed: level {self.pct(n):.1f}%"
            elif not put.get("ok"):
                outcome = f"failed: put back ({put.get('failure') or 'tube not in its cell'})"
            else:
                outcome = "pass"
        elif stopped:
            outcome = f"stopped: {stopped}"
        elif self.marks:
            outcome = "marked: " + ", ".join(self.marks)
        elif rack == "destination_rack" and put.get("ok"):
            fixed = [r for r in self.rules_used if r not in ("R15", "R16", "R21")]
            outcome = "fixed" if fixed else "pass"
        else:
            outcome = f"failed: {put.get('failure')}"
        return {
            "start": self.start.stem,
            "fault": self.faults.fault.as_dict() if self.faults.fault else None,
            "recover": self.recover,
            "job": self.job.as_dict(),
            "outcome": outcome,
            "rack": rack,
            "level_pct": round(self.pct(n), 2),
            "in_window": abs(n - self.target) <= self.window,
            "balls": c,
            "topups": self.topups,
            "rules": self.rules_used,
            "marks": self.marks,
            "put_back": put,
            "watcher_max": {k: round(float(v), 2) for k, v in self.stats.items()},
            "touched": sorted({(a, w) for a, t in self.watch.touched.items() for w in t}),
            "log": self.log + [(round(t - self.t0, 2), m) for t, m in self.faults.log],
            "watchers": self.watchers,
            "cheat": self.cheat,
            "spill_read": self.spilled(),
            "spill_true": c["spilled"] + c["air"],
            "sim_seconds": round(self.data.time - self.t0, 1),
            "wall_seconds": round(time.time() - self.wall, 1),
        }


def _steps(a: np.ndarray, b: np.ndarray, step: float = 0.001) -> list[np.ndarray]:
    """Places from a (not included) to b, at most ``step`` apart."""
    n = max(1, math.ceil(float(np.linalg.norm(b - a)) / step))
    return [a + (b - a) * i / n for i in range(1, n + 1)]


def _load(path: Path):
    try:
        from .scene import load
    except ImportError:
        return pour.start.load(path)
    return load(path)


def run_case(
    start: str,
    case: str,
    recover: bool = True,
    film: Path | None = None,
    out: Path | None = None,
    measure_only: bool = False,
    watchers: str = "truth",
) -> dict:
    fault, target = faults.CASES[case] if case != "normal" else (None, 50.0)
    job = JobSheet(target_pct=target)
    title = f"{case}  |  {start}  |  recovery {'on' if recover else 'off'}"
    s = Session(
        STARTS / f"{start}.npy",
        job,
        fault,
        recover=recover,
        film=film,
        title=title,
        measure_only=measure_only,
        watchers=watchers,
    )
    result = s.run()
    result["case"] = case
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{case}__{start}__{'on' if recover else 'off'}.json").write_text(
            json.dumps(result, indent=1, default=str)
        )
    return result
