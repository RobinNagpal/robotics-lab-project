"""A short video of the safety feature at work: v3's job runs, a person reaches in, the arm slows, stops, and
carries on once the hand has gone.

It runs one real guarded job (as ``run_guarded.py --hand person --detector yolo``: YOLO from the signed
registry, stop distances, floor scanner), records the side view and the safety camera with the guard's action
written on top, and stops the job a few seconds after the arm first carries on after a hold. The video is cut
from just before the slow-down that led to that hold.

    pixi run python demo_video.py                      # seed 4, about 5 minutes, one process
    pixi run python demo_video.py --seed 5 --speed 1   # another job, real time

Writes ``docs/2-solution/images/demo-stop-and-resume.mp4`` (and ``.gif``) and the run's safety log in
``results/demo_video/``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import run_guarded  # sets up the paths to v3's code

HERE = Path(__file__).resolve().parent
OUT = HERE / "docs" / "2-solution" / "images"
SIDE_W, SIDE_H = 800, 600
FPS = 20
LOOK = {  # how each action is shown: words and colour
    "run": ("RUN", "full speed, as v3 planned", (40, 160, 70)),
    "slow": ("SLOW", "25% speed", (230, 150, 20)),
    "hold": ("HOLD", "stopped, waiting for the hand to go", (210, 40, 40)),
    "stop": ("STOP", "emergency stop", (120, 0, 0)),
}


class Done(BaseException):
    """Ends the job once the clip is recorded (a BaseException, so no ``except Exception`` in v3 catches
    it)."""


class KeepLast:
    """Passes the detector's answers through unchanged, keeping the last one (its hand boxes are drawn)."""

    def __init__(self, inner):
        self.inner = inner
        self.last = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def detect(self, frame):
        self.last = self.inner.detect(frame)
        return self.last


def font(size: int):
    from PIL import ImageFont

    for name in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Recorder:
    """Called before every physics step; saves a frame every ``speed / FPS`` simulated seconds."""

    def __init__(self, folder: Path, speed: float, after: float, longest: float):
        self.folder = folder
        self.every = speed / FPS  # simulated s between frames: half speed shows each 1/40 s for 1/20 s
        self.after = after  # s to keep recording after the arm carries on
        self.longest = longest  # s of simulation at most
        self.next_t = 0.0
        self.frames: list[tuple[float, str]] = []  # (time, action) per saved frame
        self.held = False
        self.end_t: float | None = None
        self.guard = self.person = self.keep = None
        self.fonts = (font(34), font(20), font(18))

    def attach(self, model, guard, person, keep) -> None:
        import mujoco

        self.guard, self.person, self.keep = guard, person, keep
        self.side = mujoco.Renderer(model, height=SIDE_H, width=SIDE_W)
        self.cam = mujoco.Renderer(model, height=600, width=800)
        self.view = mujoco.MjvCamera()
        self.view.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.view.lookat[:] = (0.55, 0.3, 0.2)
        self.view.distance = 2.9
        self.view.azimuth = 215.0
        self.view.elevation = -30.0

    def __call__(self, model, data) -> None:
        t = float(data.time)
        action = self.guard.action
        if action == "hold":
            self.held = True
        elif self.held and action == "run" and self.end_t is None:
            self.end_t = t + self.after
        if (self.end_t is not None and t >= self.end_t) or t > self.longest:
            raise Done
        if t + 1e-9 < self.next_t:
            return
        self.next_t += self.every
        self.save(model, data, t, action)

    def save(self, model, data, t: float, action: str) -> None:
        from PIL import Image, ImageDraw

        import cameras
        import ssm

        big, mid, small = self.fonts
        self.side.update_scene(data, camera=self.view)
        side = Image.fromarray(self.side.render())
        self.cam.update_scene(data, camera=cameras.SAFETY.name)
        cam = Image.fromarray(self.cam.render())
        d = ImageDraw.Draw(cam)
        last = self.keep.last
        if last is not None:
            for x0, y0, x1, y1 in last.boxes:
                d.rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), outline=(255, 0, 200), width=4)
                d.text((x0, max(0, y0 - 26)), "hand", fill=(255, 0, 200), font=mid)

        bar = 96
        img = Image.new("RGB", (SIDE_W * 2 + 10, SIDE_H + bar + 34), (250, 250, 250))
        img.paste(side, (0, bar))
        img.paste(cam, (SIDE_W + 10, bar))
        d = ImageDraw.Draw(img)
        word, meaning, colour = LOOK.get(action, (action.upper(), "", (80, 80, 80)))
        d.rounded_rectangle((12, 12, 190, 84), radius=10, fill=colour)
        d.text((101, 48), word, fill="white", font=big, anchor="mm")
        d.text((208, 18), meaning, fill=(20, 20, 20), font=mid)
        speed = self.guard.speed_setting()
        at_bench = self.guard.scanner is not None and self.guard.scanner.tripped(t)
        points = self.person.points(model, data)
        gap = ssm.distance(points, ssm.robot_points(model, data)) if points is not None else None
        stop_at = ssm.stop_distance(speed)
        hand = (
            "no hand in view"
            if gap is None
            else f"hand {gap:.2f} m from the robot (stops below {stop_at:.2f} m)"
        )
        bench = "someone at the bench (floor scanner)" if at_bench else "nobody at the bench"
        d.text((208, 50), f"{bench}   ·   {hand}", fill=(60, 60, 60), font=small)
        d.text((SIDE_W * 2 - 4, 18), f"t = {t:5.1f} s", fill=(20, 20, 20), font=mid, anchor="ra")
        y = SIDE_H + bar + 8
        d.text((10, y), "Side view (for people only)", fill=(90, 90, 90), font=small)
        d.text((SIDE_W + 20, y), "Safety camera, YOLO v5's boxes in pink", fill=(90, 90, 90), font=small)
        img.save(self.folder / f"f{len(self.frames):05d}.jpg", quality=90)
        self.frames.append((t, action))


def clip_range(frames: list[tuple[float, str]], lead: float) -> tuple[int, int]:
    """From ``lead`` s before the slow-down that led to the first hold, to the last frame."""
    first_hold = next(i for i, (_, a) in enumerate(frames) if a == "hold")
    start = first_hold
    while start > 0 and frames[start - 1][1] != "run":
        start -= 1
    t0 = frames[start][0] - lead
    while start > 0 and frames[start - 1][0] >= t0:
        start -= 1
    return start, len(frames) - start


def encode(folder: Path, start: int, count: int, out: Path, speed: float) -> None:
    mp4 = out.with_suffix(".mp4")
    gif = out.with_suffix(".gif")
    common = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-start_number", str(start)]
    src = ["-i", str(folder / "f%05d.jpg"), "-frames:v", str(count)]
    subprocess.run(
        [
            *common,
            *src,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "24",
            "-vf",
            "scale=1280:-2",
            str(mp4),
        ],
        check=True,
    )
    palette = "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse"
    subprocess.run([*common, *src, "-vf", palette, str(gif)], check=True)
    print(f"wrote {mp4} and {gif} ({count / FPS:.1f} s at {speed:g}x speed)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--rng", type=int, default=0, help="the person's and the lighting's random numbers")
    p.add_argument("--speed", type=float, default=0.5, help="playback speed: 0.5 is half speed")
    p.add_argument("--lead", type=float, default=2.5, help="s of video before the slow-down")
    p.add_argument("--after", type=float, default=3.0, help="s of video after the arm carries on")
    p.add_argument("--longest", type=float, default=200.0, help="give up after this many simulated s")
    p.add_argument("--out", default=str(OUT / "demo-stop-and-resume"))
    a = p.parse_args()

    import test_scenes

    import detector as D
    import guard as G
    import keys
    import scene_plus
    import sensing
    from registry import Registry
    from safety_log import SafetyLog

    logs = HERE / "results" / "demo_video"
    logs.mkdir(parents=True, exist_ok=True)
    key = keys.load()
    log = SafetyLog(logs / f"log_seed{a.seed:02d}.jsonl", key=key)
    registry = Registry(run_guarded.MODELS / "registry.json", key=key)
    version = registry.active
    rng = np.random.default_rng([a.rng, a.seed])  # the lighting, as run_guarded draws it
    lighting = str(rng.choice(list(scene_plus.LIGHTING), p=[0.25, 0.5, 0.25]))
    light_scale = float(rng.uniform(*scene_plus.LIGHTING[lighting]))
    plain_build = test_scenes.build

    with tempfile.TemporaryDirectory() as tmp:
        rec = Recorder(Path(tmp), a.speed, a.after, a.longest)

        def build(seed_: int, changed: bool):
            model, data, truth = plain_build(seed_, changed)
            scene_plus.set_lighting(model, light_scale)
            person = sensing.Person(
                model, data, np.random.default_rng([a.rng, a.seed, 1]), reaches=True, rule="ssm", walk_up=True
            )
            camera = sensing.SafetyCamera(person, np.random.default_rng([a.rng, a.seed, 2]), render=True)
            path = run_guarded.MODELS / registry.models[version]["file"]
            keep = KeepLast(D.load(path, registry, log, sensing.yolo_builder(rule="ssm")))
            guard = G.Guard(
                model, data, camera, keep, log, limits=G.Limits(), scanner=sensing.FloorScanner(person)
            )
            guard.before_physics.append(person.before_physics)
            person.speed = guard.speed_setting
            rec.attach(model, G.attach(guard), person, keep)
            guard.before_physics.append(rec)
            return model, data, truth

        run = run_guarded.v3_whole_run()
        test_scenes.build = build
        G.install()
        try:
            with scene_plus.patched():
                run.run_seed((a.seed, run_guarded.step0_from_truth(a.seed)))
            print("the job finished before a full slow - hold - carry on cycle was recorded")
        except Done:
            pass
        finally:
            test_scenes.build = plain_build
            G.uninstall()
            log.close()
        if not any(act == "hold" for _, act in rec.frames):
            sys.exit("no hold was recorded: try another --seed or --rng")
        start, count = clip_range(rec.frames, a.lead)
        print(f"clip: {rec.frames[start][0]:.1f} s to {rec.frames[-1][0]:.1f} s of the job")
        encode(Path(tmp), start, count, Path(a.out), a.speed)


if __name__ == "__main__":
    main()
