"""The numbers and the chart for the tube-in-the-fingers page, from the runs of grip.run.

python -m grip.analyse [--figure PATH]

nocheat    whole medium pours with and without the cheat (Step 2 reading the tube's true place)
table      the normal pattern: the arm angle at which the first ball lands, by fill (no cheat)
turns      turns made while moving in: how much of the turn is left when the balls start
midturns   turns made in the middle of the pour: the finger-opening rule and the flow-pattern rule
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path

import numpy as np

from .run import RUNS

FULL = 150  # balls in a full medium source
OPENING_LIMIT = 0.3  # mm: the fingers this much wider than their narrowest so far in the pour: the tube moved
FLOW_MARGIN = 3.0  # degrees past the normal first-ball angle for the fill now ...
FLOW_WAIT = 1.5  # ... with no new ball for this long: the tube tips less than the arm


def load(plan: str) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((RUNS / plan).glob("*.json"))]


def pouring(r: dict) -> list[dict]:
    return [x for x in r["rows"] if x["phase"] in ("find flow", "pour", "top up")]


def normal_pattern() -> tuple[list[float], list[float], dict]:
    by = collections.defaultdict(list)
    for r in load("table"):
        if r.get("first"):
            by[r["fill"]].append(r["first"]["tilt"])
    fills = sorted(by)
    return fills, [st.mean(by[f]) for f in fills], by


def opening_alarm(r: dict) -> float | None:
    """When the fingers first open OPENING_LIMIT wider than their narrowest so far in the pour, or None."""
    rows = pouring(r)
    if not rows:
        return None
    low = rows[0]["gap_mm"]
    for x in rows:
        low = min(low, x["gap_mm"])
        if x["gap_mm"] - low > OPENING_LIMIT:
            return x["t"]
    return None


def widest(r: dict) -> float:
    rows = pouring(r)
    low, worst = rows[0]["gap_mm"], 0.0
    for x in rows:
        low = min(low, x["gap_mm"])
        worst = max(worst, x["gap_mm"] - low)
    return worst


def flow_alarm(r: dict, fills, means) -> float | None:
    last_n = last_t = None
    for x in pouring(r):
        if last_n is None or x["scale"] > last_n:
            last_n, last_t = x["scale"], x["t"]
        fill_now = (r["start_balls"] - x["scale"]) / FULL
        if x["tilt"] > float(np.interp(fill_now, fills, means)) + FLOW_MARGIN and x["t"] - last_t > FLOW_WAIT:
            return x["t"]
    return None


def fault_time(r: dict) -> float | None:
    return next((x["t"] for x in r["rows"] if x["fault"]), None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()

    print("## Step 1: whole medium pours, with and without the cheat\n")
    print("| scene | fill | cheat | level % | in 48-52 | spilled | lip most (mm) | turned most (deg) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in load("nocheat"):
        print(
            f"| {r['start']} | {100 * r['start_balls'] / r['source_full']:.0f}% | {r['cheat']} | "
            f"{r['level_pct']} | "
            f"{r['in_window']} | {r['spilled']} | {r['lip_max_mm']:.1f} | {r['turned_max']:.1f} |"
        )

    fills, means, by = normal_pattern()
    print("\n## Step 2: the normal pattern (no cheat)\n")
    print("| fill | probes | first ball at arm angle: mean (range) |")
    print("|---|---|---|")
    for f, m in zip(fills, means, strict=True):
        print(f"| {f:.0%} | {len(by[f])} | {m:.1f} ({min(by[f]):.1f} to {max(by[f]):.1f}) |")

    print("\n## Step 3a: turns made while moving in (how much is left when the balls start)\n")
    left = collections.defaultdict(list)
    for r in load("turns"):
        if r.get("first"):
            left[r["turn"]].append(r["first"]["row"]["turned"])
    for k in sorted(left):
        print(
            f"made {k:+d} deg: turned {st.mean(left[k]):.1f} deg when the first ball came "
            f"({len(left[k])} probes)"
        )

    normals = [r for p in ("nocheat", "table", "midturns", "turns") for r in load(p) if pouring(r)]
    normals = [r for r in normals if not r.get("fault") and r.get("cheat") is False]
    w = sorted(widest(r) for r in normals)
    print(
        f"\nNormal runs ({len(w)}): the fingers widened at most {w[-1]:.2f} mm in a pour; "
        f"2nd most {w[-2]:.2f}"
    )

    print("\n## Step 3b: turns in the middle of the pour (no recovery)\n")
    print(
        "| made turn | pours | opening alarm (caught, s after the turn) | flow alarm (caught, s after) "
        "| spilled | level % |"
    )
    print("|---|---|---|---|---|---|")
    by_turn = collections.defaultdict(list)
    for r in load("midturns"):
        by_turn[r["turn"]].append(r)
    for k in sorted(by_turn):
        rs = by_turn[k]
        tf = [fault_time(r) or 0.0 for r in rs]
        op = [opening_alarm(r) for r in rs]
        fl = [flow_alarm(r, fills, means) for r in rs]
        op_s = [round(a - t, 1) for a, t in zip(op, tf, strict=True) if a is not None]
        fl_s = [round(a - t, 1) for a, t in zip(fl, tf, strict=True) if a is not None]
        print(
            f"| {k:+d} | {len(rs)} | {len(op_s)} of {len(rs)} {op_s} | {len(fl_s)} of {len(rs)} {fl_s} | "
            f"{[r['spilled'] for r in rs]} | {[r['level_pct'] for r in rs]} |"
        )

    if args.figure:
        _figure(args.figure, fills, means, by, by_turn)


def _figure(path: Path, fills, means, by, by_turn) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    a = ax[0]
    for f in fills:
        a.scatter([f * 100] * len(by[f]), by[f], s=14, color="#9aa7b8")
    a.plot([f * 100 for f in fills], means, "o-", color="#1f4e8c", label="normal: the average")
    a.set_xlabel("how full the source is (%)")
    a.set_ylabel("arm angle when the first ball lands (degrees)")
    a.set_title("The normal pattern: medium tubes, no cheat")
    a.legend(frameon=False)
    a = ax[1]
    colours = {0: "#222222", 5: "#e0a030", 10: "#d06020", 15: "#b01818"}
    shown = set()
    for k in (0, -5, 5, -10, 10, -15, 15):
        for r in by_turn.get(k, [])[:1]:
            rows = pouring(r)
            tf = fault_time(r) or rows[0]["t"]
            t = [x["t"] - tf for x in rows]
            low = rows[0]["gap_mm"]
            g = [x["gap_mm"] - low for x in rows]
            lab = "normal pour (from its start)" if k == 0 else f"turned {abs(k)} degrees"
            a.plot(
                t,
                g,
                color=colours[abs(k)],
                lw=1.4,
                ls="-" if k >= 0 else "--",
                label=None if lab in shown else lab,
            )
            shown.add(lab)
    a.axhline(OPENING_LIMIT, color="#555555", ls=":", lw=1)
    a.text(-6.5, OPENING_LIMIT + 0.03, "alarm limit 0.3 mm", fontsize=9, color="#555555")
    a.axvline(0, color="#888888", lw=0.8)
    a.set_xlim(-7, 8)
    a.set_xlabel("seconds from the turn (made at 20% full)")
    a.set_ylabel("finger opening change (mm)")
    a.set_title("The finger opening, normal and turned (dashed: the other way)")
    a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"\nfigure: {path}")


if __name__ == "__main__":
    main()
