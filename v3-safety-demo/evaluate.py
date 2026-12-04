"""How well the hand detector and the box rule pick the right zone, on pictures it never trained on.

For every picture: YOLO's hand boxes, then ``box_zone`` turns them into a zone (clear, warning, stop) with the
depth picture, compared with the true zone from the simulation. Two kinds of error, always reported apart:

- **missed**: the true zone is more serious than the one chosen (a hand in the stop zone, and the arm only
  slows or carries on). This is the one that matters for safety.
- **false alarm**: the chosen zone is more serious than the true one (the arm slows or stops for nothing).

Each rate comes with its 95% upper confidence bound (exact binomial, Clopper-Pearson), and is broken down by
condition: lighting, hand colour, sleeve, hand height, hand size, how much of the hand shows.

References: **perfect boxes** through the same rule (the true hand boxes from the labels: what the rule alone
costs); YOLO's boxes through the **worst-case height rule** (no depth); and the pictures where the hand is in
a zone but hidden from the camera (counted apart: the camera's limit, not the detector's).

The detector's confidence threshold is chosen on the validation pictures (the lowest-miss threshold whose
false alarms stay under ``MAX_FALSE_ALARMS``; among equal misses, the lowest), never on the test pictures.
From v4 on (30 Nov 2026): validation is 1,200 pictures (``val`` + ``val_extra``), and with ``--current`` the
false alarms on clear validation pictures must stay within half of release rule 3's slack of the current
version's test rate (v3 failed rule 3 when its threshold was chosen without this).

Added 4 Dec 2026, before the sealed test set was first used (test plan sections 4 and 6.2):

- ``--split sealed`` evaluates the sealed test set (``data/sealed/``) instead of the ``test`` pictures. The
  output keys still say "test": they mean "the evaluated split", named under "split".
- ``--version vN`` evaluates a released model from the signed registry: its file's bytes are checked against
  the registry, and its approved threshold and picture size are used as they are (the validation rule is still
  run, and the output says whether it would pick the same threshold). ``--weights`` is for candidates, as
  before: their threshold is chosen on validation.
- "per picture": one compact row per evaluated picture, [name, job seed, true zone, chosen zone] (zones as
  numbers: 0 clear, 1 warning, 2 stop), so two evaluations of the same pictures can be paired
  (``release_check.py`` rule 6).
- "by job" and a **job-cluster bootstrap**: pictures from the same job are not independent (same arm moves,
  same tubes), so whole jobs are resampled with replacement to see how much the rates move from job to job.
- In "test by condition", each condition also gets its stop-zone misses and whether it supports a claim on its
  own: only with at least ``CLAIM_MIN_STOP`` stop-zone hands (zero misses in 299 shows below 1% at 95%).
- "provenance": the git commit and file fingerprints the result was made with; ``--procedure`` refuses to run
  if the code changed since a signed procedure record (``freeze_procedure.py``).

    python evaluate.py --weights runs/v1/weights/best.pt --name v1
    python evaluate.py --version v5 --name v5_sealed --split sealed --procedure results/procedure_v2.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

import box_zone
import dataset
import keys
import provenance
import scene_plus
import zones
from registry import Registry

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "hands"
RESULTS = HERE / "results"
MODELS = HERE / "models"
THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
MAX_FALSE_ALARMS = 0.10  # share of pictures, on validation, when choosing the threshold
FALSE_CLEAR_SLACK = 0.01  # release rule 3's slack (release_check.FALSE_SLACK); half of it is aimed at
ZONE = {z.name: int(z) for z in zones.Zone}
CLAIM_MIN_STOP = 299  # stop-zone hands a condition needs for a claim of its own (test plan 4.3)
BOOTSTRAP_RESAMPLES = 10_000  # job-cluster bootstrap: how many times the jobs are resampled
BOOTSTRAP_SEED = 20261204  # its random seed, fixed so the same pictures always give the same bound

MISSED = "missed (hand in a zone, less serious zone chosen)"
MISSED_STOP = "missed stop (hand in stop zone, arm not stopped)"
FALSE_ANY = "false alarm (more serious zone than true)"
FALSE_CLEAR = "false alarm when clear"


def upper_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """The exact (Clopper-Pearson) one-sided upper bound on a rate seen as k out of n."""
    if n == 0:
        return float("nan")
    if k >= n:
        return 1.0
    alpha = 1 - confidence

    def cdf(p: float) -> float:  # P(X <= k) for X ~ Binomial(n, p), in logs (n is in the thousands)
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        lp, lq, ln = math.log(p), math.log1p(-p), math.lgamma(n + 1)
        return sum(
            math.exp(ln - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
            for i in range(k + 1)
        )

    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def load_meta(split: str) -> list[dict]:
    """A split's pictures. Each row remembers where its files live: the split's folder (validation is two
    splits from v4 on) under its root (``data/hands``, or ``data/sealed`` for the sealed set).
    """
    root = dataset.out_dir(split)
    rows = [json.loads(line) for line in (root / "meta" / f"{split}.jsonl").read_text().splitlines()]
    for r in rows:
        r["_split"] = split
        r["_root"] = root
    return rows


def picture_file(r: dict, kind: str, suffix: str) -> Path:
    """Where a row's picture (``kind`` "images") or depth picture ("depth") is."""
    return r.get("_root", DATA) / kind / r["_split"] / f"{r['name']}{suffix}"


def validation() -> list[dict]:
    """The validation pictures: ``val`` (300), plus ``val_extra`` (900, added for v4) when it exists."""
    rows = load_meta("val")
    if (DATA / "meta" / "val_extra.jsonl").exists():
        rows += load_meta("val_extra")
    return rows


def detect(weights: str, rows: list[dict], imgsz: int) -> dict[str, list[tuple[float, tuple]]]:
    """YOLO's boxes for every picture, at a low threshold: {name: [(confidence, box), ...]}."""
    from ultralytics import YOLO

    model = YOLO(weights)
    out = {}
    names = [r["name"] for r in rows]
    for i in range(0, len(names), 64):
        batch = [str(picture_file(r, "images", ".jpg")) for r in rows[i : i + 64]]
        for name, res in zip(
            names[i : i + 64],
            model.predict(batch, imgsz=imgsz, conf=min(THRESHOLDS), device="mps", verbose=False),
            strict=True,
        ):
            out[name] = [
                (float(c), tuple(float(v) for v in b))
                for c, b in zip(res.boxes.conf.tolist(), res.boxes.xyxy.tolist(), strict=True)
            ]
    return out


def choose_zones(world, rows: list[dict], boxes_of, depth: bool = True) -> list[int]:
    """The zone for each picture from its boxes: with the depth picture if ``depth`` (the safety feature's
    rule), else the worst-case height rule (no depth).
    """
    model, data = world
    out = []
    for r in rows:
        boxes = boxes_of(r)
        if not depth:
            out.append(int(box_zone.zone_of_boxes(model, data, boxes)))
        elif not boxes:
            out.append(0)
        else:
            d = dataset.load_depth(picture_file(r, "depth", ".png"))
            out.append(int(box_zone.zone_of_boxes_depth(model, data, boxes, d)))
    return out


def tally(rows: list[dict], chosen: list[int]) -> dict:
    """Missed and false alarms, over all pictures and per true zone."""
    true = [ZONE[r["zone"]] for r in rows]
    n = len(rows)
    in_zone = [i for i in range(n) if true[i] > 0]
    missed = [i for i in in_zone if chosen[i] < true[i]]
    missed_stop = [i for i in range(n) if true[i] == 2 and chosen[i] < 2]
    false = [i for i in range(n) if chosen[i] > true[i]]
    clear = [i for i in range(n) if true[i] == 0]
    false_on_clear = [i for i in clear if chosen[i] > 0]

    def rate(k, total):
        return {
            "k": len(k),
            "n": len(total),
            "rate": len(k) / len(total) if total else None,
            "upper95": upper_bound(len(k), len(total)),
        }

    return {
        "pictures": n,
        MISSED: rate(missed, in_zone),
        MISSED_STOP: rate(missed_stop, [i for i in range(n) if true[i] == 2]),
        FALSE_ANY: rate(false, list(range(n))),
        FALSE_CLEAR: rate(false_on_clear, clear),
    }


def conditions(r: dict) -> dict[str, str]:
    """The conditions a picture is counted under, for the breakdown."""
    out = {"lighting": r["lighting"], "goal": r["goal"]}
    if r.get("hand"):
        out["hand"] = r["hand"]
        out["sleeve"] = r["sleeve"]
        out["hand size"] = (
            "small (<0.95)" if r["size"] < 0.95 else "large (>1.05)" if r["size"] > 1.05 else "medium"
        )
        h = r["hand_height"]
        out["hand height"] = "low (<20 cm)" if h < 0.2 else "high (>35 cm)" if h > 0.35 else "middle"
        px = r["hand_pixels"]
        out["hand showing"] = "hidden (<12 px)" if px < 12 else "partly (<300 px)" if px < 300 else "fully"
    return out


def breakdown(rows: list[dict], chosen: list[int]) -> dict:
    """Per condition value: misses, false alarms, stop-zone misses, and whether it supports its own claim.

    "goal" (where the reach was aimed) is not an operating condition, only a check on the drawing of reaches.
    """
    groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        for key, value in conditions(r).items():
            groups[key][value].append(i)
    out = {}
    for key, values in groups.items():
        out[key] = {}
        for value, idx in sorted(values.items()):
            t = tally([rows[i] for i in idx], [chosen[i] for i in idx])
            if key == "goal":
                claim = "not a condition"
            elif t[MISSED_STOP]["n"] >= CLAIM_MIN_STOP:
                claim = "yes"
            else:
                claim = f"no: under {CLAIM_MIN_STOP} stop-zone hands, reported only"
            out[key][value] = {
                "pictures": len(idx),
                "missed": t[MISSED],
                "false alarm": t[FALSE_ANY],
                "missed stop": t[MISSED_STOP],
                "claim": claim,
            }
    return out


def by_job(rows: list[dict], chosen: list[int]) -> dict[str, dict[str, int]]:
    """The counts behind the headline rates, per recorded job (its seed)."""
    out: dict[str, dict[str, int]] = {}
    for r, c in zip(rows, chosen, strict=True):
        t = ZONE[r["zone"]]
        j = out.setdefault(
            str(r["seed"]),
            {
                "pictures": 0,
                "stop-zone hands": 0,
                "missed stop": 0,
                "hands in a zone": 0,
                "missed (any zone)": 0,
                "clear pictures": 0,
                "false alarms when clear": 0,
            },
        )
        j["pictures"] += 1
        j["stop-zone hands"] += t == 2
        j["missed stop"] += t == 2 and c < 2
        j["hands in a zone"] += t > 0
        j["missed (any zone)"] += t > 0 and c < t
        j["clear pictures"] += t == 0
        j["false alarms when clear"] += t == 0 and c > 0
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def job_bootstrap(jobs: dict[str, dict[str, int]]) -> dict:
    """Job-cluster bootstrap (test plan 4.2): draw as many jobs as there are, with replacement, add up their
    counts, and take the rate; ``BOOTSTRAP_RESAMPLES`` times. The 95th percentile of those rates is a
    one-sided 95% bound that allows for pictures of one job being alike. The same draws serve every rate.
    """
    names = list(jobs)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(names), size=(BOOTSTRAP_RESAMPLES, len(names)))
    out: dict = {
        "jobs": len(names),
        "resamples": BOOTSTRAP_RESAMPLES,
        "rng seed (numpy default_rng)": BOOTSTRAP_SEED,
        "bound": "95th percentile of the resampled rates (one-sided 95%); resamples with no trials left out",
    }
    for what, k_key, n_key in (
        ("missed stop", "missed stop", "stop-zone hands"),
        ("missed (any zone)", "missed (any zone)", "hands in a zone"),
        ("false alarm when clear", "false alarms when clear", "clear pictures"),
    ):
        k = np.array([jobs[j][k_key] for j in names])
        n = np.array([jobs[j][n_key] for j in names])
        ks, ns = k[draws].sum(axis=1), n[draws].sum(axis=1)
        rates = ks[ns > 0] / ns[ns > 0]
        out[what] = {
            "k": int(k.sum()),
            "n": int(n.sum()),
            "rate": float(k.sum() / n.sum()) if n.sum() else None,
            "bootstrap upper95": float(np.quantile(rates, 0.95)) if len(rates) else None,
            "clopper-pearson upper95": upper_bound(int(k.sum()), int(n.sum())),
        }
    return out


def write_json(path: Path, result: dict) -> None:
    """The result with one line per picture in "per picture" (thousands of rows), the rest indented."""
    rows = result.pop("per picture")
    text = json.dumps(result, indent=1)
    assert text.endswith("\n}")
    per_picture = ",\n  ".join(json.dumps(r) for r in rows)
    path.write_text(text[:-2] + ',\n "per picture": [\n  ' + per_picture + "\n ]\n}\n")
    result["per picture"] = rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--version", help="a released model from the signed registry, with its threshold")
    which.add_argument("--weights", help="a candidate's weights: its threshold is chosen on validation")
    p.add_argument("--name", required=True)
    p.add_argument("--split", choices=["test", "sealed"], default="test", help="the pictures evaluated")
    p.add_argument(
        "--imgsz", type=int, default=640, help="picture size for --weights (--version: registry's)"
    )
    p.add_argument(
        "--current", default=None, help="the current version's evaluation: cap clear false alarms near it"
    )
    p.add_argument("--procedure", default=None, help="a signed procedure record: refuse to run if it changed")
    args = p.parse_args()
    if args.procedure:
        provenance.require(args.procedure)  # before anything else: the final test runs only unchanged code

    model, _ = scene_plus.build(0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # the safety camera is fixed: any scene gives its pose
    world = (model, data)

    entry = None
    weights, imgsz = args.weights, args.imgsz
    tmp = None
    if args.version:
        # The registry's file, its bytes checked against the signed registry, written to a private temporary
        # file (Ultralytics loads from a file), so the bytes checked are the bytes evaluated.
        registry = Registry(MODELS / "registry.json", key=keys.load())
        if args.version not in registry.models:
            raise SystemExit(f"{args.version} is not in the registry")
        blob, entry = registry.read_approved(MODELS / registry.models[args.version]["file"])
        if entry["version"] != args.version:
            raise SystemExit(f"the file of {args.version} holds version {entry['version']}")
        imgsz = int(entry["settings"].get("imgsz", 640))
        fd, tmp = tempfile.mkstemp(suffix=".pt")
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
        weights = tmp

    try:
        val, test = validation(), load_meta(args.split)
        found_val = detect(weights, val, imgsz)
        found = detect(weights, test, imgsz)
    finally:
        if tmp:
            os.remove(tmp)

    by_threshold = {}
    for th in THRESHOLDS:
        chosen = choose_zones(world, val, lambda r, th=th: [b for c, b in found_val[r["name"]] if c >= th])
        by_threshold[th] = tally(val, chosen)
    cap_clear = 1.0
    if args.current:
        # Aim at release rule 3 on validation: false alarms on clear pictures within half its slack of the
        # current version's (its published test rate). The candidate's own test pictures play no part.
        current = json.loads(Path(args.current).read_text())
        cap_clear = current["test"][FALSE_CLEAR]["rate"] + FALSE_CLEAR_SLACK / 2
    ok = [
        th
        for th in THRESHOLDS
        if by_threshold[th][FALSE_ANY]["rate"] <= MAX_FALSE_ALARMS
        and by_threshold[th][FALSE_CLEAR]["rate"] <= cap_clear
    ]
    # Fewest misses on validation; among thresholds that miss equally, the lowest (changed 30 Nov 2026, before
    # v3's second evaluation): 300 validation pictures often can't tell thresholds apart; the old tie-break
    # (the highest) leans the unsafe way. False alarms are already capped above and by release rule 5.
    rule_choice = min(ok or THRESHOLDS, key=lambda th: (by_threshold[th][MISSED]["k"], th))
    threshold = float(entry["settings"]["threshold"]) if entry else rule_choice

    def yolo(r):
        return [b for c, b in found[r["name"]] if c >= threshold]

    def perfect(r):
        return [r["box"]] if r["box"] else []

    chosen = choose_zones(world, test, yolo)
    hidden = [i for i, r in enumerate(test) if r["zone"] != "CLEAR" and r["box"] is None]
    jobs = by_job(test, chosen)
    result = {"split": args.split}
    if entry:
        result |= {
            "version": args.version,
            "weights": f"models/{entry['file']}",
            "model sha256 (checked against the signed registry)": entry["sha256"],
            "threshold (from registry)": threshold,
            "validation rule would choose": rule_choice,
        }
    else:
        result |= {"weights": args.weights, "threshold (chosen on validation)": threshold}
    result |= {
        "picture size": imgsz,
        "validation pictures": len(val),
        "cap on clear false alarms (validation)": None if not args.current else round(cap_clear, 4),
        "validation by threshold": {str(k): v for k, v in by_threshold.items()},
        "test": tally(test, chosen),
        "test, perfect boxes (the rule alone)": tally(test, choose_zones(world, test, perfect)),
        "test, no depth (worst-case height rule)": tally(test, choose_zones(world, test, yolo, depth=False)),
        "test, hand in a zone but hidden from the camera": len(hidden),
        # The sealed set's quota top-up (dataset.py --focus quota) adds stop-zone pictures to fill every
        # condition to 299; the random pictures alone keep the operating conditions' own mix.
        "test, random pictures only (no quota top-up)": None
        if not any(r.get("quota") for r in test)
        else tally(
            [r for r in test if not r.get("quota")],
            [c for r, c in zip(test, chosen, strict=True) if not r.get("quota")],
        ),
        "test by condition": breakdown(test, chosen),
        "by job": jobs,
        "job-cluster bootstrap (resampling jobs)": job_bootstrap(jobs),
        "provenance": provenance.provenance(args.procedure),
        "per picture (columns)": ["name", "job seed", "true zone", "chosen zone (YOLO + depth)"],
        "per picture": [
            [r["name"], r["seed"], ZONE[r["zone"]], c] for r, c in zip(test, chosen, strict=True)
        ],
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"evaluation_{args.name}.json"
    write_json(out, result)

    print(f"split: {args.split} ({len(test)} pictures)")
    names = ["test", "test, random pictures only (no quota top-up)", "test, perfect boxes (the rule alone)"]
    for name in [*names, "test, no depth (worst-case height rule)"]:
        if result[name] is None:
            continue
        print(name)
        for k, v in result[name].items():
            if isinstance(v, dict):
                print(f"  {k}: {v['k']} of {v['n']} ({v['rate']:.2%}, 95% upper bound {v['upper95']:.2%})")
    print("by job (seed: missed stop / stop-zone hands, false alarms / clear pictures)")
    for seed, j in jobs.items():
        print(
            f"  {seed}: {j['missed stop']} / {j['stop-zone hands']}, "
            f"{j['false alarms when clear']} / {j['clear pictures']}"
        )
    boot = result["job-cluster bootstrap (resampling jobs)"]
    print(f"job-cluster bootstrap ({boot['jobs']} jobs, {boot['resamples']} resamples)")
    for what in ("missed stop", "missed (any zone)", "false alarm when clear"):
        b = boot[what]
        bound = "n/a" if b["bootstrap upper95"] is None else f"{b['bootstrap upper95']:.2%}"
        print(
            f"  {what}: {b['k']} of {b['n']}, bootstrap upper {bound}, "
            f"Clopper-Pearson upper {b['clopper-pearson upper95']:.2%}"
        )
    no_claim = [
        f"{group} = {value} ({v['missed stop']['n']} stop-zone hands)"
        for group, values in result["test by condition"].items()
        for value, v in values.items()
        if v["claim"].startswith("no:")
    ]
    print(f"conditions with no claim of their own: {', '.join(no_claim) or 'none'}")
    if entry:
        print(f"threshold {threshold} (registry); validation rule would choose {rule_choice}")
    else:
        print(f"threshold {threshold} (chosen on validation)")
    print(f"hidden hands in a zone: {len(hidden)}; saved {out}")


if __name__ == "__main__":
    main()
