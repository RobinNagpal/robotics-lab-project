"""Side by side: what a person met in each closed-loop run (``run_guarded.py --hand person``).

For each run folder under ``results/``: reaches, contacts while the robot moved, the closest gap while it
moved, how long stops took, the time the arm was held or slowed, and the jobs loaded and balanced.

    python compare_runs.py person_perfect person_perfect_ssm person_yolo_v3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def summarise(name: str) -> dict:
    rows = json.loads((RESULTS / name / "results.json").read_text())
    visits = [v for r in rows for v in r.get("visits", [])]
    stops = [s for r in rows for s in r.get("guard", {}).get("stops", [])]
    stop_s = [s["seconds"] for s in stops if s.get("seconds") is not None]
    after = [v["stop_after"] for v in visits if v.get("stop_after") is not None]
    gaps = [v["gap_moving"] for v in visits if v.get("gap_moving") is not None]
    seps = [v["separation"] for v in visits if v.get("separation") is not None]
    sim = sum(r.get("sim_seconds") or r.get("guard", {}).get("sim_seconds", 0) for r in rows)
    return {
        "run": name,
        "rule": rows[0].get("rule", "fixed"),
        "floor scanner": rows[0].get("floor_scanner", False),
        "detector": rows[0].get("detector"),
        "jobs": len(rows),
        "loaded and balanced": sum(bool(r.get("all_samples_loaded") and r.get("balanced")) for r in rows),
        "reaches": len(visits),
        "reaches that went to stop": sum(v.get("deepest") == "stop" for v in visits),
        "reaches touching the robot while it moved": sum(v["contact_moving"] > 0 for v in visits),
        "reaches already inside the stop distance when the hand appeared": sum(
            v.get("entered_stop") is not None and v["entered_stop"] - v["start"] < 0.05 for v in visits
        ),
        "closest gap while moving (m)": round(min(gaps), 3) if gaps else None,
        "closest to the robot's outline (m)": round(min(seps), 3) if seps else None,
        "longest stop (s)": round(max(stop_s), 3) if stop_s else None,
        "longest from entering stop to standstill (s)": round(max(after), 3) if after else None,
        "held (s)": round(sum(r.get("guard", {}).get("held_seconds", 0) for r in rows), 1),
        "slowed (s)": round(sum(r.get("guard", {}).get("slow_seconds", 0) for r in rows), 1),
        "job time (s)": round(sim, 1),
        "normal-layer stops": sum(bool(r.get("guard", {}).get("stopped_by_normal_layer")) for r in rows),
        "errors": [f"seed {r['seed']}: {r['error']}" for r in rows if r.get("error")],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default=None, help="also write the table as JSON here")
    a = p.parse_args()
    table = [summarise(n) for n in a.runs]
    keys = list(table[0])
    width = max(len(k) for k in keys)
    for k in keys:
        print(f"{k:<{width}}  " + "  ".join(f"{str(t[k]):>22}" for t in table))
    if a.out:
        Path(a.out).write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
