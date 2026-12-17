"""The recovery test: every failure case on the test scenes, with the boss's recovery on and off.

Each run is one whole task from a saved Step 1b start (both tubes held at the pouring point): the pour,
with one failure made on purpose, the boss's recovery (or none), the check, and the tubes put back. One
JSON file per run goes to ``--out``; with ``--film``, one video per case (recovery on, on the first
scene) goes to the docs.

    python -m recovery.run --workers 6
    python -m recovery.run --cases 3-spill 4-slip --starts seed150_size200 --modes on
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

# The simulation and Step 0's detector before PyTorch: the other way round, two copies of the OpenMP
# library load and the process stops.
from . import session  # noqa: F401
from .faults import CASES

TEST = (
    "seed151_size150",
    "seed152_size150",
    "seed154_size150",
    "seed150_size200",
    "seed153_size200",
    "seed156_size200",
)
# The 72 % target needs a source that holds enough: only these test scenes' sources start full enough.
HIGH = ("seed150_size200", "seed153_size200")
VIDEOS = Path(__file__).resolve().parents[2] / "docs" / "failure-recovery" / "phase-1" / "videos"


def _job(args) -> dict:
    import torch

    torch.set_num_threads(1)
    from .session import run_case

    case, start, recover, film, out, watchers = args
    try:
        return run_case(start, case, recover=recover, film=film, out=out, watchers=watchers)
    except Exception as e:  # one broken run must not stop the others
        import traceback

        r = {"case": case, "start": start, "recover": recover, "outcome": f"crashed: {e!r}"}
        r["trace"] = traceback.format_exc()
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{case}__{start}__{'on' if recover else 'off'}.json").write_text(json.dumps(r, indent=1))
        return r


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument("--starts", nargs="+", default=list(TEST))
    parser.add_argument("--modes", nargs="+", default=["on", "off"], choices=["on", "off"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--film", action="store_true", help="one video per case, recovery on, first scene")
    parser.add_argument("--film-start", default=None, help="the scene filmed (default: the first)")
    parser.add_argument("--out", type=Path, default=Path("runs/test"))
    parser.add_argument(
        "--watchers",
        default="truth",
        choices=["truth", "phase2", "phase2-truelip"],
        help="phase2: tray camera, finger opening, lip cameras; phase2-truelip: the same, lip from the truth",
    )
    parser.add_argument("--videos", type=Path, default=VIDEOS, help="where the videos go")
    args = parser.parse_args()
    jobs = []
    for case in args.cases:
        starts = [s for s in args.starts if s in HIGH] if case.endswith("high") else args.starts
        filmed = args.film_start if args.film_start in starts else starts[0]
        for start in starts:
            for mode in args.modes:
                filming = args.film and mode == "on" and start == filmed
                film = args.videos / f"{case}.mp4" if filming else None
                jobs.append((case, start, mode == "on", film, args.out, args.watchers))
    # The filmed runs first, so their videos are ready soonest.
    jobs.sort(key=lambda j: j[3] is None)
    t0 = time.time()
    print(f"{len(jobs)} runs, {args.workers} at a time", flush=True)
    # One fresh process per run: a worker that ran an earlier run gave wrong results in later ones (the
    # camera and the level reading drifted apart; measured, cause not found), so none is reused.
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_job, jobs):
            line = {k: r.get(k) for k in ("case", "start", "recover", "outcome", "level_pct", "rules")}
            line["spilled"] = (r.get("balls") or {}).get("spilled")
            if str(r.get("watchers")).startswith("phase2"):
                line["tray_camera_new"] = r.get("spill_read")
            print(f"{time.time() - t0:5.0f} s {json.dumps(line)}", flush=True)


if __name__ == "__main__":
    main()
