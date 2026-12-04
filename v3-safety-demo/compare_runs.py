"""Side by side: what a person met in each closed-loop run (``run_guarded.py --hand person``).

For each run folder under ``results/``: reaches, contacts while the robot moved, the closest gap while it
moved, how long stops took, the time the arm was held or slowed, and the jobs loaded and balanced.

Then the reach-level trials of the test plan (3.1, section 4.2, test P2-7): every reach whose hand came inside
the stop distance S (truth) while the robot was moving. For each, the **stop-command delay**: from the hand
entering S to the guard's first hold or stop command, read from the job's trace (``trace_seedNN.json``, one
line per camera decision, every 0.1 s). It is 0 when a hold or stop was already in force at entry. A
**separation violation** is a trial with no stop command within the reaction time T_r (``ssm.T_REACT``, 0.2 s)
or none at all before the reach ended. A **reach-level failure** is a trial with contact while the robot moved
or a separation violation. The reach-level part passes with 0 failures in at least 299 trials (95% upper bound
under 1%); P2-7 as a whole also needs no trial whose hand appeared already inside S (the plan's rule for known
weakness 3), which is reported apart.

Runs with injected events (``run_guarded.py --fault`` / ``--estop``: P2-14, P3-2, P3-6, P3-8) add the
injections made of those asked, how many passed (``inject.judge``: the hold within 150 ms of the first bad
frame's decision, standing still within the stop allowance, no restart before 1 s of good frames, and for the
emergency stop: latched, stopped until the reset, the reset alone moving nothing), and the worst times. Every
run gives the jobs that stayed within the speed and space limits (``limits_check``: P3-1(b), the random
detector's test).

``--total`` adds a column counting several run folders as one campaign (for example two passes over the same
job seeds with different random numbers for the person): every count is made again over all their reaches.

    python compare_runs.py person_perfect_ssm person_yolo_v5
    python compare_runs.py person_yolo_v5 person_yolo_v5_b --total --out results/compare_v5.json
"""

from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import evaluate
import guard as G
import inject
import provenance
import ssm

RESULTS = Path(__file__).resolve().parent / "results"
STOP_COMMANDS = {G.HOLD, G.STOP}
# s: the trace's times are rounded to the millisecond, the reaches' times are not. A decision logged at the
# same physics step (1 ms) as the hand's entry was already in force at that step.
SAME_STEP = 0.0005
TOLERANCE = 0.001  # s allowed over T_r for rounding, when counting separation violations
TRIALS_NEEDED = 299  # reaches with 0 failures for a 95% upper bound under 1% (test plan 4.1)


def appeared_inside(visit: dict) -> bool:
    """Whether the hand was inside S as it came into sight (a known weakness, reported apart)."""
    return visit.get("entered_stop") is not None and visit["entered_stop"] - visit["start"] < 0.05


def stop_delay(visit: dict, times: list[float], trace: list) -> float | None:
    """Seconds from the hand entering S to a hold or stop command (0 if one was in force already), or None
    when no hold or stop came before the reach ended.
    """
    entered = visit["entered_stop"]
    end = visit.get("end")
    end = float("inf") if end is None else end
    i = bisect.bisect_right(times, entered + SAME_STEP)  # trace[:i]: decisions at or before the entry
    if i > 0 and trace[i - 1][1] in STOP_COMMANDS:
        return 0.0
    for t, action, *_ in trace[i:]:
        if t > end + SAME_STEP:
            break
        if action in STOP_COMMANDS:
            return round(t - entered, 3)
    return None


def load(names: list[str]) -> tuple[list[dict], list[tuple[dict, dict]], list[str]]:
    """The result rows of the run folders, each reach with its job (and the job's trace, None if the run
    kept none), and the jobs' errors.
    """
    rows, visits, errors = [], [], []
    for name in names:
        for r in json.loads((RESULTS / name / "results.json").read_text()):
            rows.append(r)
            if r.get("error"):
                errors.append(f"{name} seed {r['seed']}: {r['error']}")
            path = RESULTS / name / f"trace_seed{r['seed']:02d}.json"
            trace = json.loads(path.read_text()) if path.exists() else None
            job = {"run": name, "seed": r["seed"], "trace": trace}
            if trace is not None:
                job["times"] = [x[0] for x in trace]
            visits += [(v, job) for v in r.get("visits", [])]
    return rows, visits, errors


def one(rows: list[dict], key: str, default=None):
    """A setting shared by the rows, or all their values joined when they differ."""
    values = sorted({str(r.get(key, default)) for r in rows})
    return values[0] if len(values) == 1 else " / ".join(values)


def summarise(names: list[str], label: str | None = None) -> dict:
    rows, pairs, errors = load(names)
    visits = [v for v, _ in pairs]
    stops = [s for r in rows for s in r.get("guard", {}).get("stops", [])]
    stop_s = [s["seconds"] for s in stops if s.get("seconds") is not None]
    after = [v["stop_after"] for v in visits if v.get("stop_after") is not None]
    gaps = [v["gap_moving"] for v in visits if v.get("gap_moving") is not None]
    seps = [v["separation"] for v in visits if v.get("separation") is not None]
    sim = sum(r.get("sim_seconds") or r.get("guard", {}).get("sim_seconds", 0) for r in rows)

    # The trials of P2-7: the hand inside S while the robot moved (it was not already still at entry).
    trials = [
        (v, job)
        for v, job in pairs
        if v.get("entered_stop") is not None
        and (v.get("stopped") is None or v["stopped"] > v["entered_stop"])
    ]
    touched = [v["contact_moving"] > 0 for v, _ in trials]
    n = len(trials)
    no_trace = [f"{job['run']} seed {job['seed']}" for _, job in trials if job["trace"] is None]
    if no_trace:
        delays = violations = failures = None
        note = f"no trace for {', '.join(sorted(set(no_trace)))}: stop-command delays unknown"
    else:
        delays = [stop_delay(v, job["times"], job["trace"]) for v, job in trials]
        late = [d is None or d > ssm.T_REACT + TOLERANCE for d in delays]
        violations = sum(late)
        failures = sum(a or b for a, b in zip(touched, late, strict=True))
        note = None
    known = [d for d in delays or [] if d is not None]
    injections = [x for r in rows for x in r.get("injections", [])]
    per_step = {r["injection_summary"]["per step"] for r in rows if r.get("injection_summary")}
    inj = (
        inject.summarise(injections, per_step.pop() if len(per_step) == 1 else None, len(rows))
        if any(r.get("injection_summary") for r in rows)
        else None
    )
    checked = [r["limits_check"] for r in rows if r.get("limits_check")]
    return {
        "run": label or names[0],
        "rule": one(rows, "rule", "fixed"),
        "floor scanner": one(rows, "floor_scanner", False),
        "detector": one(rows, "detector"),
        "jobs": len(rows),
        "loaded and balanced": sum(bool(r.get("all_samples_loaded") and r.get("balanced")) for r in rows),
        "reaches": len(visits),
        "reaches that went to stop": sum(v.get("deepest") == "stop" for v in visits),
        "reaches touching the robot while it moved": sum(v["contact_moving"] > 0 for v in visits),
        "reaches already inside the stop distance when the hand appeared": sum(map(appeared_inside, visits)),
        "closest gap while moving (m)": round(min(gaps), 3) if gaps else None,
        "closest to the robot's outline (m)": round(min(seps), 3) if seps else None,
        "longest stop (s)": round(max(stop_s), 3) if stop_s else None,
        "longest from entering stop to standstill (s)": round(max(after), 3) if after else None,
        "held (s)": round(sum(r.get("guard", {}).get("held_seconds", 0) for r in rows), 1),
        "slowed (s)": round(sum(r.get("guard", {}).get("slow_seconds", 0) for r in rows), 1),
        "job time (s)": round(sim, 1),
        "normal-layer stops": sum(bool(r.get("guard", {}).get("stopped_by_normal_layer")) for r in rows),
        # P2-7, reach level (test plan 4.2).
        "reaches inside S while the robot moved (trials)": n,
        "trials already inside S when the hand appeared": sum(appeared_inside(v) for v, _ in trials),
        "trials with a hold or stop already in force at entry": (
            None if delays is None else sum(d == 0.0 for d in delays)
        ),
        "longest stop-command delay (s)": max(known) if known else None,
        "trials with no stop command at all": None if delays is None else sum(d is None for d in delays),
        f"separation violations (no stop command within T_r = {ssm.T_REACT:.2f} s)": violations,
        "trials touching the robot while it moved": sum(touched),
        "reach-level failures (k)": failures,
        "reach-level failure rate, 95% upper bound": (
            None if failures is None or n == 0 else round(evaluate.upper_bound(failures, n), 4)
        ),
        f"reach-level part passed (0 failures in at least {TRIALS_NEEDED} trials)": (
            None if failures is None else (n >= TRIALS_NEEDED and failures == 0)
        ),
        # The plan (P2-7) also fails the test while hands are first seen already inside S (known weakness 3:
        # the camera's view at the bench edge), even when the stop comes in time.
        "P2-7 passed (also no trial whose hand appeared already inside S)": (
            None
            if failures is None
            else (n >= TRIALS_NEEDED and failures == 0 and not any(appeared_inside(v) for v, _ in trials))
        ),
        # Injected events (P2-14, P3-2, P3-6, P3-8), and the limits (P3-1(b)).
        "injections made / asked": None if inj is None else f"{inj['made']} / {inj['asked']}",
        "injections passed": None if inj is None else f"{inj['passed']} of {inj['made']}",
        "injections: longest fault-to-hold / hold-to-standstill (s)": (
            None
            if inj is None
            else f"{inj['longest fault to hold (s)']} / {inj['longest hold to standstill (s)']}"
        ),
        "jobs within the speed and space limits (P3-1(b))": (
            f"{sum(c['within'] for c in checked)} of {len(checked)}" if checked else None
        ),
        "note": note,
        "errors": errors,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--total", action="store_true", help="add a column counting all the runs as one campaign")
    p.add_argument("--out", default=None, help="also write the table as JSON here")
    a = p.parse_args()
    table = [summarise([n]) for n in a.runs]
    if a.total:
        table.append(summarise(a.runs, label="total"))
    keys = list(table[0])
    width = max(len(k) for k in keys)
    for k in keys:
        print(f"{k:<{width}}  " + "  ".join(f"{str(t[k]):>22}" for t in table))
    if a.out:
        out = {"runs": table, "provenance": provenance.provenance()}
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
