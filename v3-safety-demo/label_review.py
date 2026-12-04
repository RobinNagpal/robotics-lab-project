"""The label review of test plan P2-4: 200 pictures, checked by eye against their labels.

Labels come from MuJoCo's segmentation, so errors come from the label *definition* (the box rule, the zone
rule, the 12-pixel visibility rule, hands hidden from the camera), not from people. This script:

1. **Checks every picture automatically** (all splits): the YOLO label file agrees with the recorded box, a
   box exists exactly when at least ``dataset.MIN_PIXELS`` hand pixels show, and the zone agrees with the
   recorded reach (``zones.STOP_RADIUS``, ``zones.WARNING_RADIUS``). Written to ``auto_checks.json``.
2. **Draws the review sample**, stratified as the plan says: 100 pictures with a hand in a zone (warning or
   stop), 50 clear pictures with a person, 50 with nobody. Each stratum is half from the pictures v5 was
   trained and validated on and half from the test pictures (the old test set and the sealed set). Fixed
   random seed, duplicates (same picture bytes) removed. Written to ``sample.csv``.
3. **Writes the review sheet**, ``sheet.html``: each picture with its label box (green), the stop and warning
   circles drawn at the hand's height (red, orange; a guide, since the zone uses the hand's closest point),
   a zoom on the box, the recorded truth, and buttons to mark it right or wrong. Marks are kept in the
   browser and exported with "Download results (CSV)".

The pass mark (plan P2-4): 0 errors in 200 shows a label error rate under 1.5% (95%). Any error found is
explained and the rule fixed.

    pixi run python label_review.py            # writes results/label_review/
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path

import numpy as np

import cameras
import zones
from dataset import MIN_PIXELS

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "label_review"
W, H = cameras.SAFETY.width, cameras.SAFETY.height
# v5 was trained and validated on these
DEVELOPMENT = ["train", "train_extra", "train_extra2", "val", "val_extra"]
TEST = ["test", "sealed"]
STRATA = {"hand in a zone": 100, "clear, person present": 50, "nobody": 50}
SEED = 20261204
DEFAULT_HEIGHT = 0.15  # m: the circle height when a picture records no hand height


def split_dirs(split: str) -> tuple[Path, str]:
    root = HERE / "data" / ("sealed" if split == "sealed" else "hands")
    return root, split


def fingerprints(split: str) -> dict[str, str]:
    path = HERE / "manifests" / ("sealed/sealed.csv" if split == "sealed" else f"{split}.csv")
    with path.open() as f:
        return {r["name"]: r["image_sha256"] for r in csv.DictReader(f)}


def read_split(split: str) -> list[dict]:
    root, name = split_dirs(split)
    sha = fingerprints(split)
    rows = []
    for line in (root / "meta" / f"{name}.jsonl").read_text().splitlines():
        r = json.loads(line)
        r["split"] = split
        r["image"] = root / "images" / name / f"{r['name']}.jpg"
        r["label file"] = root / "labels" / name / f"{r['name']}.txt"
        r["sha256"] = sha[r["name"]]
        rows.append(r)
    return rows


def stratum(r: dict) -> str:
    if r.get("goal") == "nobody":
        return "nobody"
    if r["zone"] in ("WARNING", "STOP"):
        return "hand in a zone"
    return "clear, person present"


def label_boxes(path: Path) -> list[list[float]]:
    """The label file's boxes in pixels (x0, y0, x1, y1)."""
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        _, cx, cy, bw, bh = (float(v) for v in line.split())
        out.append([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H])
    return out


def auto_check(r: dict) -> list[str]:
    """Rule checks a computer can do; the eye checks what it cannot."""
    problems = []
    boxes = label_boxes(r["label file"]) if r["label file"].exists() else None
    if boxes is None:
        return ["no label file"]
    pixels = r.get("hand_pixels") or 0
    if r.get("box") is None and boxes:
        problems.append("label file has a box but the record has none")
    if r.get("box") is not None:
        if len(boxes) != 1:
            problems.append(f"record has a box, label file has {len(boxes)}")
        elif max(abs(a - b) for a, b in zip(boxes[0], r["box"], strict=True)) > 1.5:
            problems.append("label box differs from the recorded box by more than 1.5 px")
    if pixels >= MIN_PIXELS and r.get("box") is None and r.get("goal") != "nobody":
        problems.append(f"{pixels} hand pixels show but there is no box")
    if 0 < pixels < MIN_PIXELS and r.get("box") is not None:
        problems.append(f"only {pixels} hand pixels show but there is a box")
    reach = r.get("reach")
    if reach is not None:
        want = "STOP" if reach < zones.STOP_RADIUS else "WARNING" if reach < zones.WARNING_RADIUS else "CLEAR"
        if want != r["zone"]:
            problems.append(f"zone {r['zone']} but reach {reach} m gives {want}")
    elif r["zone"] != "CLEAR":
        problems.append(f"zone {r['zone']} with no reach recorded")
    return problems


def circle_px(cam_model, cam_data, radius: float, height: float) -> list[list[float]]:
    a = np.linspace(0, 2 * np.pi, 145)
    pts = np.stack(
        [
            zones.ARM_BASE[0] + radius * np.cos(a),
            zones.ARM_BASE[1] + radius * np.sin(a),
            np.full_like(a, height),
        ],
        axis=1,
    )
    px, front = cameras.to_pixels(cam_model, cam_data, cameras.SAFETY.name, pts, W, H)
    return [[round(float(x), 1), round(float(y), 1)] for (x, y), f in zip(px, front, strict=True) if f]


def sample(rows: list[dict], rng: np.random.Generator) -> list[dict]:
    seen, unique = set(), []
    for r in rows:
        key = r["sha256"]  # the picture's fingerprint from the manifests: the same picture is drawn once
        if key not in seen:
            seen.add(key)
            unique.append(r)
    picked = []
    for name, n in STRATA.items():
        for group, splits in (("development", DEVELOPMENT), ("test", TEST)):
            pool = [r for r in unique if stratum(r) == name and r["split"] in splits]
            take = n // 2
            if len(pool) < take:
                raise SystemExit(f"only {len(pool)} pictures for {name} / {group}, need {take}")
            for i in rng.choice(len(pool), size=take, replace=False):
                picked.append({**pool[int(i)], "stratum": name, "group": group})
    order = rng.permutation(len(picked))  # mixed, so strata are not reviewed in blocks
    return [picked[int(i)] for i in order]


def card(i: int, r: dict, cam_model, cam_data) -> str:
    rel = Path("..") / ".." / r["image"].relative_to(HERE)
    boxes = label_boxes(r["label file"])
    h = r.get("hand_height") or DEFAULT_HEIGHT
    circles = ""
    for radius, colour in ((zones.STOP_RADIUS, "#e53935"), (zones.WARNING_RADIUS, "#fb8c00")):
        pts = " ".join(f"{x},{y}" for x, y in circle_px(cam_model, cam_data, radius, h))
        circles += (
            f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2" '
            f'stroke-dasharray="6 4" opacity="0.8"/>'
        )
    rects = "".join(
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" fill="none" '
        f'stroke="#00e676" stroke-width="2"/>'
        for x0, y0, x1, y1 in boxes
    )
    if boxes:
        x0, y0, x1, y1 = boxes[0]
        pad = max(30.0, 0.8 * max(x1 - x0, y1 - y0))
        vx, vy = max(0.0, x0 - pad), max(0.0, y0 - pad)
        vw, vh = min(W - vx, x1 - x0 + 2 * pad), min(H - vy, y1 - y0 + 2 * pad)
        zoom = (
            f'<svg class="zoom" viewBox="{vx:.1f} {vy:.1f} {vw:.1f} {vh:.1f}">'
            f'<image href="{rel}" width="{W}" height="{H}"/>{rects}</svg>'
        )
    else:
        zoom = '<div class="zoom none">no box in the label</div>'
    facts = [
        ("picture", f"{r['split']}/{r['name']}"),
        ("stratum", f"{r['stratum']} ({r['group']})"),
        ("label zone", r["zone"].lower()),
        (
            "reach",
            "–"
            if r.get("reach") is None
            else f"{r['reach']:.3f} m (stop < {zones.STOP_RADIUS}, warning < {zones.WARNING_RADIUS})",
        ),
        ("hand pixels", f"{r.get('hand_pixels', 0)} (box needs ≥ {MIN_PIXELS})"),
        ("boxes in label", str(len(boxes))),
        ("hand height", "–" if r.get("hand_height") is None else f"{r['hand_height']:.2f} m"),
        ("look", " / ".join(str(r[k]) for k in ("hand", "sleeve") if r.get(k)) or "–"),
        ("lighting, goal", f"{r.get('lighting')}, {r.get('goal')}"),
    ]
    auto = r["auto problems"]
    facts_html = "".join(f"<tr><th>{k}</th><td>{html.escape(str(v))}</td></tr>" for k, v in facts)
    auto_html = (
        f'<p class="auto bad">automatic check: {html.escape("; ".join(auto))}</p>'
        if auto
        else '<p class="auto">automatic checks: ok</p>'
    )
    return f"""
<div class="card" id="c{i}" data-name="{r["split"]}/{r["name"]}">
  <div class="pics">
    <svg class="full" viewBox="0 0 {W} {H}">
      <image href="{rel}" width="{W}" height="{H}"/>{circles}{rects}
    </svg>
    {zoom}
  </div>
  <div class="side">
    <h3>{i + 1} / 200</h3>
    <table>{facts_html}</table>
    {auto_html}
    <div class="mark">
      <button data-v="ok">Label right</button>
      <button data-v="error">Label wrong</button>
    </div>
    <select class="kind">
      <option value="">if wrong: what?</option>
      <option>box does not fit the visible hand</option>
      <option>visible hand without a box</option>
      <option>box where no hand shows</option>
      <option>zone wrong</option>
      <option>12-pixel rule applied wrongly</option>
      <option>other</option>
    </select>
    <input class="note" placeholder="note (optional)">
  </div>
</div>"""


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Label review (P2-4)</title>
<style>
body {{ font: 14px/1.4 -apple-system, Helvetica, Arial, sans-serif; margin: 0; background: #f4f5f7;
       color: #222; }}
header {{ position: sticky; top: 0; background: #1f3864; color: #fff; padding: 10px 20px; z-index: 2;
          display: flex; gap: 20px; align-items: center; flex-wrap: wrap; }}
header button {{ font-size: 14px; padding: 5px 12px; }}
.intro {{ max-width: 1100px; margin: 16px auto; padding: 0 20px; }}
.card {{ display: flex; gap: 16px; background: #fff; margin: 14px auto; max-width: 1200px; padding: 12px;
         border-radius: 6px; border-left: 6px solid #bbb; }}
.card.ok {{ border-left-color: #2e7d32; }} .card.error {{ border-left-color: #c62828; background: #fff5f5; }}
.pics {{ display: flex; gap: 10px; align-items: flex-start; }}
.full {{ width: 560px; height: 420px; background: #000; }}
.zoom {{ width: 260px; height: 260px; background: #000; }}
.zoom.none {{ display: flex; align-items: center; justify-content: center; color: #aaa; font-size: 13px; }}
.side {{ flex: 1; min-width: 260px; }} .side h3 {{ margin: 0 0 6px; }}
table {{ border-collapse: collapse; font-size: 13px; }} th {{ text-align: left; padding: 2px 8px 2px 0;
  color: #555; font-weight: 600; white-space: nowrap; vertical-align: top; }} td {{ padding: 2px 0; }}
.auto {{ font-size: 12px; color: #2e7d32; }} .auto.bad {{ color: #c62828; font-weight: 600; }}
.mark button {{ font-size: 14px; padding: 6px 14px; margin: 6px 6px 6px 0; cursor: pointer; }}
.card.ok .mark button[data-v=ok] {{ background: #2e7d32; color: #fff; }}
.card.error .mark button[data-v=error] {{ background: #c62828; color: #fff; }}
.kind, .note {{ width: 100%; margin-top: 4px; font-size: 13px; padding: 3px; box-sizing: border-box; }}
body.unmarked .card.ok, body.unmarked .card.error {{ display: none; }}
</style></head><body>
<header>
  <strong>Label review, test plan P2-4</strong>
  <span id="progress"></span>
  <label><input type="checkbox" id="only"> show unmarked only</label>
  <button id="dl">Download results (CSV)</button>
</header>
<div class="intro">
<p><b>What to check on each picture.</b> The <span style="color:#00a152">green box</span> should fit the
hand pixels the camera sees (part of a hand may be hidden by the robot; then the box covers only the visible
part). A hand with fewer than {min_px} pixels showing gets no box, by rule. A picture with "nobody" should
have no box. The <span style="color:#e53935">red</span> and <span style="color:#fb8c00">orange</span> dashed
circles are the stop ({stop} m) and warning ({warn} m) zones drawn at the hand's height: a guide for the zone
label, which uses the hand's closest point to the arm's base seen from above. Mark each picture "right" or
"wrong"; if wrong, say what. Marks are saved in this browser as you go; download the CSV at the end and keep
it next to this sheet.</p>
<p>Pass mark: 0 wrong labels in 200 shows a label error rate under 1.5% (95%). {auto_summary}</p>
</div>
{cards}
<script>
const KEY = "label-review-p2-4-{seed}";
const state = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const cards = [...document.querySelectorAll(".card")];
function save() {{ localStorage.setItem(KEY, JSON.stringify(state)); progress(); }}
function paint(c) {{ const s = state[c.dataset.name] || {{}}; c.classList.toggle("ok", s.v === "ok");
  c.classList.toggle("error", s.v === "error"); c.querySelector(".kind").value = s.kind || "";
  c.querySelector(".note").value = s.note || ""; }}
function progress() {{ const vals = Object.values(state); const n = vals.filter(s => s.v).length;
  const e = vals.filter(s => s.v === "error").length;
  document.getElementById("progress").textContent = n + " of " + cards.length + " marked, " + e + " wrong"; }}
cards.forEach(c => {{
  const name = c.dataset.name; paint(c);
  c.querySelectorAll(".mark button").forEach(b => b.onclick = () => {{
    state[name] = {{ ...(state[name] || {{}}), v: b.dataset.v }}; paint(c); save(); }});
  c.querySelector(".kind").onchange = e => {{
    state[name] = {{ ...(state[name] || {{}}), kind: e.target.value }}; save(); }};
  c.querySelector(".note").oninput = e => {{
    state[name] = {{ ...(state[name] || {{}}), note: e.target.value }}; save(); }};
}});
document.getElementById("only").onchange = e => document.body.classList.toggle("unmarked", e.target.checked);
document.getElementById("dl").onclick = () => {{
  const q = s => '"' + String(s ?? "").replace(/"/g, '""') + '"';
  const lines = ["number,picture,mark,what,note"];
  cards.forEach((c, i) => {{ const s = state[c.dataset.name] || {{}};
    lines.push([i + 1, q(c.dataset.name), q(s.v), q(s.kind), q(s.note)].join(",")); }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {{ type: "text/csv" }}));
  a.download = "label_review_marks.csv"; a.click(); }};
progress();
</script></body></html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = [r for s in DEVELOPMENT + TEST for r in read_split(s)]
    problems = Counter()
    flagged = []
    for r in rows:
        r["auto problems"] = auto_check(r)
        for msg in r["auto problems"]:
            problems[msg.split(" but ")[0] if "zone" in msg else msg] += 1
        if r["auto problems"]:
            flagged.append({"picture": f"{r['split']}/{r['name']}", "problems": r["auto problems"]})
    by_split = Counter(r["split"] for r in rows)
    auto = {
        "pictures checked": len(rows),
        "by split": dict(by_split),
        "pictures with a problem": len(flagged),
        "problems": dict(problems),
        "flagged (first 200)": flagged[:200],
        "rules": {
            "label file vs recorded box": "same box within 1.5 px; a box in one only if in the other",
            "visibility": f"a box exactly when at least {MIN_PIXELS} hand pixels show",
            "zone": f"stop if reach < {zones.STOP_RADIUS} m, warning if < {zones.WARNING_RADIUS} m, "
            "else clear",
        },
    }
    (OUT / "auto_checks.json").write_text(json.dumps(auto, indent=1) + "\n")

    picked = sample(rows, np.random.default_rng(a.seed))
    with (OUT / "sample.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "number",
                "split",
                "name",
                "stratum",
                "group",
                "zone",
                "reach",
                "hand_pixels",
                "boxes in label",
                "automatic check",
                "mark (right / wrong)",
                "what was wrong",
                "note",
            ]
        )
        for i, r in enumerate(picked):
            w.writerow(
                [
                    i + 1,
                    r["split"],
                    r["name"],
                    r["stratum"],
                    r["group"],
                    r["zone"],
                    r.get("reach"),
                    r.get("hand_pixels"),
                    len(label_boxes(r["label file"])),
                    "; ".join(r["auto problems"]) or "ok",
                    "",
                    "",
                    "",
                ]
            )

    cam_model, cam_data = cameras.camera_only()
    summary = f"Automatic checks over all {len(rows):,} pictures: {len(flagged)} with a problem" + (
        f" ({', '.join(f'{k}: {v}' for k, v in problems.items())})." if flagged else "."
    )
    page = PAGE.format(
        cards="".join(card(i, r, cam_model, cam_data) for i, r in enumerate(picked)),
        min_px=MIN_PIXELS,
        stop=zones.STOP_RADIUS,
        warn=zones.WARNING_RADIUS,
        seed=a.seed,
        auto_summary=html.escape(summary),
    )
    (OUT / "sheet.html").write_text(page)
    counts = Counter((r["stratum"], r["group"]) for r in picked)
    print(summary)
    for k, v in sorted(counts.items()):
        print(f"  {k[0]:<24} {k[1]:<12} {v}")
    print(f"wrote {OUT / 'sheet.html'}, sample.csv, auto_checks.json")


if __name__ == "__main__":
    main()
