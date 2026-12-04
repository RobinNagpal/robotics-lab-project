"""The pictures in the overview docs (docs/2-solution/images/).

    pixi run python doc_figures.py            # about a minute, one process

- ``scene-person.jpg``: a recorded v3 job with a person reaching in, seen from the side (for people) and from
  the safety camera (what the detector sees), with YOLO's box.
- ``detector-views.jpg``: three safety-camera pictures: nobody there, a hand at the bench's edge, a hand next
  to the robot; YOLO's boxes and the gap to the robot.
- ``bench-top-view.png``: the bench from above with the separation distances around the robot, the safety
  camera's view and the floor scanner's strip.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3-centrifuge-loading" / "step-1-weigh"))

import cameras  # noqa: E402
import dataset  # noqa: E402
import hand  # noqa: E402
import scene_plus  # noqa: E402
import ssm  # noqa: E402
import zones  # noqa: E402

OUT = HERE / "docs" / "2-solution" / "images"
JOB = 4  # a test job
W, H = cameras.SAFETY.width, cameras.SAFETY.height


def font(size: int):
    for name in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def yolo():
    from ultralytics import YOLO

    return YOLO(str(HERE / "models" / "hand_v5.pt"))


def boxes(model, rgb: np.ndarray, threshold: float = 0.1):
    r = model.predict(rgb[:, :, ::-1].copy(), imgsz=640, conf=threshold, verbose=False, device="mps")[0]
    return [
        (tuple(int(v) for v in b), float(c))
        for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), strict=True)
    ]


def caption(img: Image.Image, text: str, size: int = 22) -> Image.Image:
    bar = 40
    out = Image.new("RGB", (img.width, img.height + bar), (255, 255, 255))
    out.paste(img, (0, bar))
    d = ImageDraw.Draw(out)
    d.text((10, 8), text, fill=(20, 20, 20), font=font(size))
    return out


def draw_boxes(img: Image.Image, found) -> None:
    d = ImageDraw.Draw(img)
    for (x0, y0, x1, y1), c in found:
        d.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline=(255, 0, 200), width=4)
        d.text((x0, max(0, y0 - 26)), f"hand {c:.2f}", fill=(255, 0, 200), font=font(22))


class World:
    def __init__(self, seed: int):
        self.model, _ = scene_plus.build(seed, awake=True)
        self.data = mujoco.MjData(self.model)
        self.job = dataset.load_job(seed)
        self.rgb = mujoco.Renderer(self.model, height=H, width=W)
        self.seg = mujoco.Renderer(self.model, height=H, width=W)
        self.seg.enable_segmentation_rendering()
        self.side = mujoco.Renderer(self.model, height=600, width=800)
        self.hand_ids = np.array([self.model.geom(hand.PREFIX + n).id for n in hand.SKIN_SHAPES])

    def moment(self, snap: int) -> None:
        dataset.set_snapshot(self.model, self.data, self.job, snap)
        scene_plus.set_lighting(self.model, 1.0)
        mujoco.mj_forward(self.model, self.data)

    def place(self, rng, goal: str | None, look: hand.Look | None = None) -> None:
        if goal is None:
            hand.place(self.model, self.data, None, np.array([1.0, 0, 0, 0]))
        else:
            hand.set_look(self.model, look or hand.Look.draw(rng))
            _, reach = hand.draw_reach(rng, self.model, self.data, 0.0, 0.0, goal=goal)
            t = rng.uniform(reach.t_arrive, reach.t_leave)
            hand.place(self.model, self.data, reach.wrist(t), reach.quat())
        mujoco.mj_forward(self.model, self.data)

    def safety(self) -> np.ndarray:
        self.rgb.update_scene(self.data, camera=cameras.SAFETY.name)
        return self.rgb.render()

    def hand_pixels(self) -> int:
        self.seg.update_scene(self.data, camera=cameras.SAFETY.name)
        return dataset.hand_box(self.seg.render(), self.hand_ids)[0]

    def gap(self) -> float:
        """The gap from the person to the robot's outline, as the separation rule measures it (ssm.py)."""
        return ssm.distance(
            zones.person_points(self.model, self.data), ssm.robot_points(self.model, self.data)
        )

    def side_view(self) -> np.ndarray:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (0.45, 0.05, 0.15)
        cam.distance = 2.5
        cam.azimuth = 215.0
        cam.elevation = -32.0
        self.side.update_scene(self.data, camera=cam)
        return self.side.render()


def scene_person(world: World, det) -> None:
    """Side view and safety camera at one moment, a hand in the stop zone near the robot."""
    rng = np.random.default_rng(7)
    snap = len(world.job["time"]) // 2
    for _ in range(400):
        world.moment(snap)
        world.place(rng, "stop")
        if world.hand_pixels() > 600 and 0.1 < world.gap() < 0.5:
            found = boxes(det, world.safety())
            if found:
                break
        snap = int(rng.integers(len(world.job["time"])))
    side = Image.fromarray(world.side_view())
    cam = Image.fromarray(world.safety())
    draw_boxes(cam, found)
    cam = cam.resize((800, 600))
    side_c = caption(side, "The scene from the side (for people only)")
    cam_c = caption(
        cam, f"The safety camera: YOLO's box in pink; hand {world.gap() * 100:.0f} cm from the robot"
    )
    out = Image.new(
        "RGB", (side_c.width + cam_c.width + 20, max(side_c.height, cam_c.height)), (255, 255, 255)
    )
    out.paste(side_c, (0, 0))
    out.paste(cam_c, (side_c.width + 20, 0))
    out.save(OUT / "scene-person.jpg", quality=88)
    print("scene-person.jpg: snapshot", snap, "gap", round(world.gap(), 3), "boxes", found)


def detector_views(world: World, det) -> None:
    rng = np.random.default_rng(3)
    panels = []
    snap = int(len(world.job["time"]) * 0.4)
    world.moment(snap)
    world.place(rng, None)
    pic = Image.fromarray(world.safety())
    found = boxes(det, np.asarray(pic))
    draw_boxes(pic, found)
    panels.append(caption(pic, f"Nobody there: no box ({len(found)} found)"))
    for goal, title in (("warning", "Hand at the bench's edge"), ("stop", "Hand next to the robot")):
        # warning: about 1 m from the arm's base; stop: within reach of it (hand.GOALS)
        for _ in range(400):
            world.moment(snap)
            world.place(rng, goal)
            if world.hand_pixels() > 500:
                found = boxes(det, world.safety())
                if found:
                    break
        pic = Image.fromarray(world.safety())
        draw_boxes(pic, found)
        g = world.gap()
        act = {"stop": "stop", "warning": "slow down", "clear": "carry on"}[ssm.zone(g, ssm.REDUCED)]
        panels.append(caption(pic, f"{title}: {g * 100:.0f} cm from the robot, so {act}"))
    w = sum(p.width for p in panels) + 20 * (len(panels) - 1)
    out = Image.new("RGB", (w, panels[0].height), (255, 255, 255))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + 20
    out = out.resize((out.width * 2 // 3, out.height * 2 // 3))
    out.save(OUT / "detector-views.jpg", quality=88)
    print("detector-views.jpg done")


def bench_top_view(world: World) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    world.moment(len(world.job["time"]) // 2)
    world.place(np.random.default_rng(0), None)
    robot = ssm.robot_points(world.model, world.data)
    # The gap from a hand 25 cm above the table to the robot's outline, over a grid.
    xs = np.linspace(-1.4, 2.6, 321)
    ys = np.linspace(-2.2, 2.2, 353)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.25)], axis=1)
    gap = np.array([ssm.distance(p[None, :], robot) for p in pts]).reshape(gx.shape)
    reduced = ssm.stop_distance(ssm.REDUCED)
    full = ssm.stop_distance(ssm.FULL)

    fig, ax = plt.subplots(figsize=(8.0, 7.6), dpi=130)
    ax.contourf(gx, gy, gap, levels=[-10, reduced, full, 100], colors=["#f2b8b5", "#fbe9c6", "#ffffff"])
    ax.contour(gx, gy, gap, levels=[reduced, full], colors=["#c0392b", "#d68910"], linewidths=2)
    # The floor scanner's strip in front of the bench and beside it (sketched: the simulation times it).
    strip = dict(fc="#d6eaf8", ec="#5dade2", alpha=0.55, lw=1)
    ax.add_patch(Rectangle((1.2, -1.2), 1.0, 2.4, **strip))
    ax.add_patch(Rectangle((-1.2, 1.2), 3.4, 1.0, **strip))
    ax.add_patch(Rectangle((-1.2, -2.2), 3.4, 1.0, **strip))
    # The bench (v3's table).
    ax.add_patch(Rectangle((-1.2, -1.2), 2.4, 2.4, fill=False, ec="#34495e", lw=2.5))
    # The safety camera's view at table height.
    half_x = cameras.SAFETY.pos[2] * math.tan(math.radians(cameras.SAFETY.fovy / 2))
    half_y = half_x * W / H
    cx = cameras.SAFETY.pos[0]
    ax.add_patch(
        Rectangle((cx - half_x, -half_y), 2 * half_x, 2 * half_y, fill=False, ec="#7d3c98", lw=1.6, ls="--")
    )
    # The robot, seen from above.
    ax.plot(robot[:, 0], robot[:, 1], "-o", color="#17202a", lw=4, ms=4)
    ax.plot([0], [0], "s", color="#17202a", ms=10)
    box = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
    ax.text(0.06, -0.14, "robot", fontsize=10, bbox=box)
    ax.text(-1.12, -1.1, "bench", color="#34495e", fontsize=10, fontweight="bold")
    ax.text(
        0.0,
        -0.62,
        f"hand closer than {reduced:.2f} m:\nstop, even at reduced speed",
        ha="center",
        fontsize=9,
        color="#922b21",
        bbox=box,
    )
    ax.text(
        -0.75,
        0.95,
        f"closer than {full:.2f} m:\nstop if the arm\nis at full speed",
        ha="center",
        fontsize=9,
        color="#9c640c",
        bbox=box,
    )
    ax.text(
        1.7,
        -0.2,
        "floor scanner\nstrip (1 m):\nsomeone here\n= reduced speed",
        ha="center",
        va="center",
        fontsize=9,
        color="#1b4f72",
        bbox=box,
    )
    ax.text(
        cx + half_x - 0.04,
        -half_y + 0.06,
        "edge of the safety\ncamera's view",
        ha="right",
        va="bottom",
        fontsize=9,
        color="#7d3c98",
        bbox=box,
    )
    ax.annotate(
        "the person walks up here,\nthen reaches in",
        xy=(1.3, 0.75),
        xytext=(1.7, 1.75),
        fontsize=9,
        ha="center",
        arrowprops=dict(arrowstyle="->"),
        bbox=box,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-1.4, 2.6)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("metres (the person's side of the bench is on the right)")
    ax.set_title(
        "The bench from above: how close a hand may come to the robot\n"
        "(at one moment of a job, hand 25 cm above the table)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(OUT / "bench-top-view.png")
    print("bench-top-view.png done")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    world = World(JOB)
    det = yolo()
    scene_person(world, det)
    detector_views(world, det)
    bench_top_view(world)


if __name__ == "__main__":
    main()
