"""Draw the pictures and short clips of docs/moving-racks/reward-system.md from recorded tries.

    python -m insertion.reward_tries      # first: plays the tries (runs/reward/*.npz)
    python -m insertion.reward_pictures   # then: docs/moving-racks/images/reward-*.png and .gif

The clips are a cut through the middle of the cell, along the way the rack moves, drawn from the real
positions in the simulation; the points beside them are the try's real points.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import env as E
from .core import CONTROL_DT, RELEASE_GATE
from .geometry import (
    CAP_HEIGHT,
    CAP_OVERLAP,
    CAP_RADIUS,
    PINCH_TO_TIP,
    RACK_HEIGHT,
    RACK_HOLE,
    RACK_PITCH,
    RACK_PLATE,
    REST_Z,
    SEAT_HALF,
    SEAT_HEIGHT,
    SEAT_WALL,
    TOP_PLATE_H,
    TUBE_OUTLINE,
)
from .train import DISCOUNT, ROOT, RUNS

OUT = ROOT.parent / "docs" / "moving-racks" / "images"
S = 2  # drawn at twice the size, then shrunk: smooth edges
INK, SOFT, GRID, PAPER = "#191919", "#666666", "#e3e3e3", "#ffffff"
RACK, TUBE, TUBE_EDGE, CAP, HAND = "#7d95b5", "#dcebfb", "#5b87b8", "#2f5f9e", "#4a4a4a"
PLUS, MINUS = "#007a14", "#c62f30"
RULES = {  # rule: (name, colour)
    "down": ("Going down", "#257de0"),
    "off_centre": ("Off the centre", "#f47230"),
    "push": ("Pushing over 1 N", "#00b894"),
    "lean": ("Leaning", "#f2a600"),
    "time": ("Time", "#ee7fac"),
    "end": ("The ending", "#6a4ce2"),
}
BEHAVIOURS = {
    "good": "Good insertion (programmed baseline)",
    "straight_down": "Straight down, never lining up",
    "hover": "Hover over the cell, never go down",
    "random": "Random moves (a new model)",
}


def font(size: int, bold: bool = False):
    for path in (
        f"/System/Library/Fonts/Supplemental/Arial{' Bold' if bold else ''}.ttf",
        f"DejaVuSans{'-Bold' if bold else ''}.ttf",
    ):
        try:
            return ImageFont.truetype(path, size * S)
        except OSError:
            continue
    return ImageFont.load_default(size * S)


class Canvas:
    """PIL drawing in final pixels."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * S, h * S), PAPER)
        self.d = ImageDraw.Draw(self.img)

    def text(self, x, y, s, size=14, color=INK, bold=False, anchor="la"):
        self.d.multiline_text((x * S, y * S), s, color, font(size, bold), anchor=anchor, spacing=4 * S)

    def line(self, pts, color=INK, width=2):
        self.d.line([(x * S, y * S) for x, y in pts], color, round(width * S), joint="curve")

    def box(self, x0, y0, x1, y1, color, radius=0):
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        self.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius * S, color)

    def poly(self, pts, color, edge=None, width=1.5):
        self.d.polygon([(x * S, y * S) for x, y in pts], color)
        if edge:
            self.line([*pts, pts[0]], edge, width)

    def dot(self, x, y, r, color):
        self.d.ellipse([(x - r - 2) * S, (y - r - 2) * S, (x + r + 2) * S, (y + r + 2) * S], PAPER)
        self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], color)

    def arrow(self, x0, y0, x1, y1, color=INK, width=2.5):
        a = np.arctan2(y1 - y0, x1 - x0)
        self.line([(x0, y0), (x1 - 6 * np.cos(a), y1 - 6 * np.sin(a))], color, width)
        tips = [(x1 - 11 * np.cos(a + s), y1 - 11 * np.sin(a + s)) for s in (0.45, -0.45)]
        self.poly([(x1, y1), *tips], color)

    def done(self) -> Image.Image:
        return self.img.resize((self.w, self.h), Image.LANCZOS)


# --- the side view ------------------------------------------------------------------------------------------


def side_view(c: Canvas, x0, floor_y, scale, rack_x, tip, axis, pinch, released):
    """The cut through the cell. ``scale``: pixels per metre; ``x0``: the pixel of x = 0. ``tip``, ``pinch``:
    (x, z); ``axis``: the tube's direction (x, z)."""

    def px(x, z):
        return x0 + x * scale, floor_y - z * scale

    def rect(x, z0, half, z1, color):
        a, b = px(rack_x + x - half, z0), px(rack_x + x + half, z1)
        c.box(a[0], a[1], b[0], b[1], color)

    left, right = px(-1, 0)[0], px(1, 0)[0]
    c.line([(max(left, x0 - 0.11 * scale), floor_y), (min(right, x0 + 0.11 * scale), floor_y)], SOFT, 2)
    rect(0, 0, 1.0 * RACK_PITCH, RACK_PLATE, RACK)
    for s in (-1, 1):
        w = SEAT_WALL / 2
        rect(s * (SEAT_HALF + w), RACK_PLATE, w, RACK_PLATE + SEAT_HEIGHT, RACK)
        rect(s * RACK_PITCH / 2, RACK_HEIGHT - RACK_PLATE, (RACK_PITCH - RACK_HOLE) / 2, RACK_HEIGHT, RACK)
        rect(s * (RACK_PITCH - 0.001), 0, 0.001, RACK_HEIGHT, RACK)

    axis = np.asarray(axis) / np.linalg.norm(axis)
    side = np.array([axis[1], -axis[0]])

    def outline(rows):
        right = [np.asarray(tip) + z * axis + r * side for z, r in rows]
        return [px(*p) for p in right + [np.asarray(tip) + z * axis - r * side for z, r in rows[::-1]]]

    c.poly(outline(list(TUBE_OUTLINE)), TUBE, TUBE_EDGE)
    z = TUBE_OUTLINE[-1][0] - CAP_OVERLAP
    c.poly(outline([(z, CAP_RADIUS), (z + CAP_HEIGHT, CAP_RADIUS)]), CAP)

    gap = CAP_RADIUS + (0.006 if released else 0.0)
    for s in (-1, 1):  # two fingers, and the hand over them
        a, b = px(pinch[0] + s * gap, pinch[1] - 0.010), px(pinch[0] + s * (gap + 0.006), pinch[1] + 0.024)
        c.box(a[0], a[1], b[0], b[1], HAND, 2)
    a, b = px(pinch[0] - 0.030, pinch[1] + 0.022), px(pinch[0] + 0.030, pinch[1] + 0.034)
    c.box(a[0], a[1], b[0], b[1], HAND, 3)


def pose(q, rack, direction):
    """One recorded moment, seen from the side along ``direction``: side_view's rack_x, tip, axis, pinch."""
    w, x, y, z = q[8:12]
    up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    tip = np.array([q[5:7] @ direction, q[7]])
    pinch = np.array([q[0:2] @ direction, q[2] + E.BASE])
    return rack @ direction, tip, np.array([up[:2] @ direction, up[2]]), pinch


# --- recorded tries -----------------------------------------------------------------------------------------


def load(name: str) -> dict:
    with np.load(RUNS / "reward" / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def one_try(data: dict, i: int) -> dict:
    n = int(data["alive"][i].sum())
    t = {k: v[i, :n] for k, v in data.items() if v.ndim >= 2}
    t["outcome"] = E.METRICS[int(t["outcome"][-1].argmax())]
    return t


def signed(v: float, digits: int = 2) -> str:
    v = round(float(v), digits) + 0.0
    return f"{'+' if v > 0 else '−' if v < 0 else ''}{abs(v):.{digits}f}"


ENDINGS = {
    "seated": ("Seated", E.R_SEATED),
    "not_seated": ("Let go, but not seated", E.R_NOT_SEATED),
    "over_force": ("Pushed over 8 N", E.R_FAIL),
    "slipped": ("Slipped in the fingers", E.R_FAIL),
    "leaned": ("Leaned over 8°", E.R_FAIL),
    "went_off": ("Went far off", E.R_FAIL),
    "timeout": ("8 s used up", E.R_TIMEOUT),
}


CAPTIONS = {  # above the rack, inside the cell, at the bottom
    "good": (
        "Above the rack: lining up, going down",
        "Inside the cell: going down gently",
        "At the bottom: letting go",
    ),
    "straight_down": (
        "Above the rack: full speed, not lined up",
        "At the plate or inside: still full speed",
        "At the bottom",
    ),
    "hover": ("Following the cell, not going down",) * 3,
}


def doing(t: dict, k: int, last: bool) -> str:
    if last:
        name, points = ENDINGS[t["outcome"]]
        return f"{name}: {signed(points, 0)}, the try ends"
    if t["released"][k]:
        return "Let go: waiting 0.5 s to see if it rests in its seat"
    above, inside, bottom = CAPTIONS[t["name"]]
    return above if t["h"][k] > TOP_PLATE_H else inside if t["h"][k] > RELEASE_GATE else bottom


def frame(t: dict, k: int, title: str, direction, totals, ylim) -> Image.Image:
    n = len(t["h"])
    last = k == n - 1
    c = Canvas(860, 500)
    c.text(24, 16, title, 18, bold=True)
    side_view(c, 200, 440, 1500, *pose(t["qpos"][k], t["rack"][k], direction), t["released"][k])
    v = (t["rack"][k] - t["rack"][max(k - 1, 0)]) @ direction / CONTROL_DT if k else 0.0
    if abs(v) > 0.002:
        x = 200 + t["rack"][k] @ direction * 1500
        c.arrow(x - np.sign(v) * 30, 458, x + np.sign(v) * 30, 458, INK)
        c.text(200, 470, f"the rack is moving, {abs(v) * 100:.1f} cm/s", 13, SOFT, anchor="ma")
    else:
        c.text(200, 470, "the rack is still", 13, SOFT, anchor="ma")

    c.text(410, 56, f"{(k + 1) * CONTROL_DT:.1f} s", 14, SOFT)
    c.text(410, 76, doing(t, k, last), 15, bold=True)
    y = 112
    c.text(700, y, "points so far", 12, SOFT, anchor="ra")
    y += 20
    for rule, (name, _) in RULES.items():
        s = totals[rule][k]
        c.text(410, y, name, 14)
        color = PLUS if s > 0.005 else MINUS if s < -0.005 else SOFT
        c.text(700, y, signed(s), 14, color, bold=abs(s) > 0.005, anchor="ra")
        y += 22
    c.line([(410, y + 2), (700, y + 2)], GRID, 1)
    c.text(410, y + 9, "Total", 16, bold=True)
    total = totals["all"][k]
    c.text(700, y + 9, signed(total), 16, PLUS if total > 0 else MINUS, bold=True, anchor="ra")

    left, right, top, bottom = 440, 830, 325, 455
    span = max(n * CONTROL_DT, 1.0)

    def at(sec, v):
        return left + (right - left) * sec / span, bottom - (bottom - top) * (v - ylim[0]) / (
            ylim[1] - ylim[0]
        )

    c.text(410, 300, "Total points over the try", 12, SOFT)
    for v in ylim[2]:
        _, gy = at(0, v)
        c.line([(left, gy), (right, gy)], SOFT if v == 0 else GRID, 1)
        c.text(left - 6, gy, signed(v, 0), 11, SOFT, anchor="rm")
    for sec in range(int(span) + 1):
        c.text(at(sec, 0)[0], bottom + 8, f"{sec} s", 11, SOFT, anchor="ma")
    pts = [at((j + 1) * CONTROL_DT, totals["all"][j]) for j in range(k + 1)]
    if len(pts) > 1:
        c.line(pts, RULES["down"][1], 2)
    c.dot(*pts[-1], 4, RULES["down"][1])
    return c.done()


def clip(args) -> str:
    name, i, title, file, ylim, every = args
    t = {**one_try(load(name), i), "name": name}
    far = t["rack"][np.linalg.norm(t["rack"], axis=1).argmax()]
    direction = far / np.linalg.norm(far) if np.linalg.norm(far) > 1e-4 else np.array([1.0, 0.0])
    totals = {r: np.cumsum(t[r]) for r in RULES}
    totals["all"] = np.cumsum(t["reward"])
    n = len(t["h"])
    ks = [*range(0, n - 1, every), n - 1]
    frames = [frame(t, k, title, direction, totals, ylim) for k in ks]
    sample = Image.new("RGB", (860, 1100), PAPER)  # the palette: from two frames, and every plain colour
    sample.paste(frames[len(frames) // 2], (0, 0))
    sample.paste(frames[-1], (0, 500))
    for j, color in enumerate((PLUS, MINUS, INK, SOFT, GRID, RACK, TUBE, TUBE_EDGE, CAP, HAND)):
        sample.paste(color, (j * 86, 1000, j * 86 + 86, 1100))
    palette = sample.quantize(64)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    ms = [100] * (len(ks) - 1) + [4000]
    frames[0].save(OUT / file, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    size = (OUT / file).stat().st_size / 1e6
    return f"{file}: {len(ks)} frames, {t['outcome']}, total {totals['all'][-1]:.2f}, {size:.1f} MB"


# --- the still pictures -------------------------------------------------------------------------------------


def points_map() -> None:
    """One insertion from left to right, with the points at each place."""
    c = Canvas(1000, 560)
    c.text(24, 16, "Where the points come from in one insertion", 18, bold=True)
    c.text(
        24,
        42,
        "Each decision (50 a second) also costs 0.005. Pushing and leaning count everywhere.",
        14,
        SOFT,
    )
    columns = (
        (0.085, 0.010, 0, False, "1. Above the rack", ("+ going down", "− off the hole's centre")),
        (0.030, 0.000, 0, False, "2. Inside the cell", ("+ going down", "− pushing over 1 N", "− leaning")),
        (0.000, 0.000, 0, True, "3. Let go, wait 0.5 s", ("+ 20 rests in its seat", "− 3 does not")),
        (
            0.052,
            0.004,
            9,
            False,
            "A failure at any time",
            ("− 10 and the try ends:", "− over 8 N, slipped,", "− leaned over 8°, far off"),
        ),
    )
    for j, (h, off, lean, released, head, lines) in enumerate(columns):
        x = 130 + j * 247
        a = np.radians(lean)
        axis = np.array([np.sin(a), np.cos(a)])
        tip = np.array([off, h + REST_Z])
        side_view(c, x, 400, 1150, 0.0, tip, axis, tip + axis * PINCH_TO_TIP, released)
        c.text(x, 422, head, 15, bold=True, anchor="ma")
        for i, s in enumerate(lines):
            sign, rest = s[0], s[1:]
            cont = j == 3 and i > 0
            text = rest.strip() if cont else f"{'+' if sign == '+' else '−'}{rest}"
            c.text(x, 448 + 22 * i, text, 14, PLUS if sign == "+" else MINUS, anchor="ma")
    c.done().save(OUT / "reward-map.png")


def small_points(i: int) -> None:
    """A good try: what each rule has added up to over time, without the ending."""
    t = one_try(load("good"), i)
    n = len(t["h"])
    sec = (np.arange(n) + 1) * CONTROL_DT
    c = Canvas(900, 440)
    c.text(24, 16, "A good try: the small points add up slowly, then the ending decides", 18, bold=True)
    c.text(24, 42, "Points so far, by rule (the ending, at the right, is off this scale)", 14, SOFT)
    left, right, top, bottom, lo, hi = 70, 690, 90, 390, -2.0, 3.0

    def at(s, v):
        return left + (right - left) * s / sec[-1], bottom - (bottom - top) * (v - lo) / (hi - lo)

    inside = int(np.argmax(t["h"] < TOP_PLATE_H))
    let_go = int(np.argmax(t["released"]))
    for k in (inside, let_go):
        c.line([(at(sec[k], 0)[0], top), (at(sec[k], 0)[0], bottom)], "#b8b8b8", 1)
    edges = (0.0, sec[inside], sec[let_go], sec[-1])
    for a, b, s in zip(edges, edges[1:], ("above the rack", "inside the cell", "let go"), strict=False):
        c.text((at(a, 0)[0] + at(b, 0)[0]) / 2, top - 18, s, 13, SOFT, anchor="ma")
    for v in range(-2, 4):
        c.line([(left, at(0, v)[1]), (right, at(0, v)[1])], SOFT if v == 0 else GRID, 1)
        c.text(left - 8, at(0, v)[1], signed(v, 0), 12, SOFT, anchor="rm")
    for s in range(int(sec[-1]) + 1):
        c.text(at(s, 0)[0], bottom + 8, f"{s} s", 12, SOFT, anchor="ma")
    ends = []
    for rule in ("down", "off_centre", "push", "lean", "time"):
        y = np.cumsum(t[rule])
        c.line([at(s, v) for s, v in zip(sec, y, strict=True)], RULES[rule][1], 2)
        ends.append([at(0, y[-1])[1], rule, y[-1]])
    ends.sort()
    for a, b in zip(ends, ends[1:], strict=False):
        b[0] = max(b[0], a[0] + 19)
    for y, rule, v in ends:
        c.dot(right + 14, y, 4, RULES[rule][1])
        c.text(right + 26, y, f"{RULES[rule][0]}  {signed(v)}", 13, anchor="lm")
    c.text(right + 14, top - 6, f"The ending  {signed(t['end'].sum(), 0)}", 15, PLUS, bold=True)
    c.done().save(OUT / "reward-good-try.png")


def behaviours() -> None:
    """The average points of each behaviour, by rule."""
    c = Canvas(960, 430)
    c.text(24, 16, "What each way of behaving earns", 18, bold=True)
    tries = len(load("good")["alive"])
    c.text(24, 42, f"Average points per try, by rule ({tries} tries each, the hardest rack motion)", 14, SOFT)
    x = 24
    for name, color in RULES.values():
        c.box(x, 74, x + 12, 86, color, 2)
        c.text(x + 18, 72, name, 13)
        x += 34 + c.d.textlength(name, font(13)) / S
    left, right, lo, hi = 300, 850, -20, 24

    def at(v):
        return left + (right - left) * (v - lo) / (hi - lo)

    for v in range(-20, 21, 10):
        c.line([(at(v), 108), (at(v), 385)], SOFT if v == 0 else GRID, 1)
        c.text(at(v), 392, signed(v, 0), 12, SOFT, anchor="ma")
    for j, (key, label) in enumerate(BEHAVIOURS.items()):
        d = load(key)
        y = 122 + j * 66
        head, _, tail = label.partition(" (") if " (" in label else label.partition(", ")
        c.text(24, y + 2, head, 14, bold=True)
        c.text(24, y + 21, tail.rstrip(")"), 13, SOFT)
        edge = {1: 0.0, -1: 0.0}
        for rule, (_, color) in RULES.items():
            v = float((d[rule] * d["alive"]).sum(1).mean())
            s = 1 if v >= 0 else -1
            a, b = at(edge[s]), at(edge[s] + v)
            edge[s] += v
            if abs(b - a) > 2.5:
                c.box(a + s, y, b - s, y + 34, color)
        total = float((d["reward"] * d["alive"]).sum(1).mean())
        c.text(at(edge[1]) + 10, y + 17, signed(total, 1), 16, PLUS if total > 0 else MINUS, True, "lm")
    c.done().save(OUT / "reward-behaviours.png")


def discount() -> None:
    """What the +20 is worth at the start, by how long the try takes."""
    c = Canvas(760, 380)
    c.text(24, 16, "The same + 20 is worth more when it comes sooner", 18, bold=True)
    c.text(24, 42, "What + 20 counts for at the start of the try, by when the tube is seated", 14, SOFT)
    left, right, top, bottom = 64, 720, 84, 335

    def at(s, v):
        return left + (right - left) * s / 8, bottom - (bottom - top) * v / 20

    for v in (0, 5, 10, 15, 20):
        c.line([(left, at(0, v)[1]), (right, at(0, v)[1])], SOFT if v == 0 else GRID, 1)
        c.text(left - 8, at(0, v)[1], str(v), 12, SOFT, anchor="rm")
    c.line([at(s, 20 * DISCOUNT ** (s / CONTROL_DT)) for s in np.linspace(0, 8, 200)], RULES["down"][1], 2)
    for s in range(9):
        c.text(at(s, 0)[0], bottom + 8, f"{s} s", 12, SOFT, anchor="ma")
    for s in (1, 3, 5, 8):
        v = 20 * DISCOUNT ** (s / CONTROL_DT)
        c.dot(*at(s, v), 4, RULES["down"][1])
        px, py = at(s, v)
        c.text(px + (4 if s < 8 else 0), py - 24, f"{v:.1f}", 14, bold=True, anchor="la" if s < 8 else "ra")
    c.done().save(OUT / "reward-discount.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--good", type=int, required=True, help="which recorded try to show")
    p.add_argument("--fail", type=int, required=True)
    p.add_argument("--hover", type=int, required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    points_map()
    small_points(a.good)
    behaviours()
    discount()
    jobs = [
        ("good", a.good, "A good insertion", "reward-good.gif", (-3, 24, (0, 10, 20)), 3),
        (
            "straight_down",
            a.fail,
            "Straight down, never lining up",
            "reward-fail.gif",
            (-12, 4, (-10, -5, 0)),
            1,
        ),
        (
            "hover",
            a.hover,
            "Hovering, never going down",
            "reward-hover.gif",
            (-9, 3, (-8, -4, 0)),
            5,
        ),
    ]
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(clip, jobs):
            print(line)


if __name__ == "__main__":
    main()
