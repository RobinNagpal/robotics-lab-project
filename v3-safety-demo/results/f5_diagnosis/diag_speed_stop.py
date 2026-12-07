"""Diagnostic for F-5 / seed 7: record every v3 arm command whose joint speed over the normal layer's window
comes near the limit (> NEAR rad/s on joints 1-5), with the guard's state and the v3 function that sent it.

Nothing in the repo is changed: guard.NormalLayer.check and Guard.__init__ are wrapped in each worker process.

    cd v3-safety-demo && pixi run python <this> --seeds 0 1 2 3 --workers 4 --detector perfect
"""

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = "/Users/hassaan/Documents/dodao/robotics-lab-project/v3-safety-demo"
sys.path.insert(0, HERE)
os.chdir(HERE)

import numpy as np  # noqa: E402

import guard as G  # noqa: E402
import run_guarded  # noqa: E402

NEAR = 1.0
REC: list[dict] = []
_check = G.NormalLayer.check
_init = G.Guard.__init__


def _guard_init(self, *a, **k):
    _init(self, *a, **k)
    self.normal._guard = self


def _wrapped_check(self, q):
    prev = np.array(self.q_hist[-1], dtype=float)
    why = _check(self, q)
    span = (len(self.q_hist) - 1) * self.dt
    per = np.abs(np.asarray(self.q_hist[-1]) - self.q_hist[0]) / span
    if per[:5].max() > NEAR or why:
        g = getattr(self, "_guard", None)
        st = [
            f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
            for f in traceback.extract_stack(limit=16)[:-1]
            if "guard.py" not in f.filename and "diag_f5" not in f.filename
        ]
        rec = {
            "why": why,
            "per_joint": np.round(per, 3).tolist(),
            "this_tick_jump": np.round(np.abs(np.asarray(q, dtype=float) - prev), 4).tolist(),
            "stack": st[-7:],
        }
        if g is not None:
            meas = g.data.qpos[g.joints]
            rec.update(
                t=round(float(g.data.time), 3),
                action=g.action,
                s=round(float(g.s), 3),
                progress=round(float(g.progress), 3),
                holding=bool(g.holding),
                resuming=g.resume is not None,
                cmd_minus_measured=np.round(np.asarray(q[:6]) - meas, 4).tolist(),
            )
        if len(REC) < 400:
            REC.append(rec)
    return why


G.NormalLayer.check = _wrapped_check
G.Guard.__init__ = _guard_init


def diag_job(args):
    REC.clear()
    try:
        r = run_guarded.job(args)
    except Exception as e:  # keep the records even if the job fails
        r = {"seed": args[0], "error": repr(e)}
    return {"seed": r.get("seed"), "error": r.get("error"), "diag": list(REC)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--detector", default="perfect")
    p.add_argument("--rng", type=int, default=0)
    p.add_argument("--out", default="/private/tmp/claude-501/s/006832459803/scratchpad/diag_f5.json")
    a = p.parse_args()
    name = "diag_f5_tmp"
    (run_guarded.OUT / name).mkdir(parents=True, exist_ok=True)
    work = [(s, "person", "set", name, a.detector, None, a.rng, "ssm", True, 120.0, {}) for s in a.seeds]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(diag_job, w) for w in work]):
            r = f.result()
            rows.append(r)
            print(f"seed {r['seed']}: {len(r['diag'])} near-limit commands, error={r['error']}", flush=True)
            json.dump(sorted(rows, key=lambda x: x["seed"]), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
