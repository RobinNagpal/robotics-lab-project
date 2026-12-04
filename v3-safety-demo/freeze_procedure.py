"""Freeze the test procedure before the sealed test set is first used, and check later that nothing changed.

Test plan section 4.4 ("Fixed before running"). A record ``results/procedure_<n>.json`` holds, at one moment:

- the model under test (the registry's active version, its fingerprint and approved settings);
- the data version (the fingerprints from ``manifests/index.json``, made by ``data_manifest.py``);
- the SHA-256 of every script that produces a number in the test report, of the fixed safety code under test,
  and of the test plan itself, with the git commit they belong to;
- the settings those scripts use (threshold rule, release rules, separation distances, watchdog limits), read
  from the code so they cannot drift from it;
- the pass criteria of the test plan, and the known deviations from a clean procedure.

The record is signed with the same key as the model registry and the safety log (``keys.py``) and committed to
git. The last record written before the sealed set is first used is the binding one: any later change to a
listed file shows up in ``--check`` and must be reported as a deviation.

    python freeze_procedure.py --name procedure_v1      # write and sign results/procedure_v1.json
    python freeze_procedure.py --check results/procedure_v1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import evaluate
import guard as G
import keys
import nobody_scan
import registry as R
import release_check
import ssm
from provenance import DATA_RECORDS, PLAN, PROCEDURE, SAFETY_CODE, fingerprints, git, sha256_file, uncommitted

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

REGISTRY = HERE / "models" / "registry.json"

PASS_CRITERIA = {
    "picture level (P2-5)": "missed stop-zone hands <= 1% per picture, one-sided 95% Clopper-Pearson upper "
    "bound, over the whole ODD, on the sealed set; every condition reported with its own count and bound; "
    "the job-cluster bootstrap is reported next to it",
    "per condition (section 4.3)": "a condition is claimed only with at least 299 stop-zone hands; a "
    "claimed condition whose point estimate is above 1% is a finding even if its bound overlaps. Conditions "
    "under 299 on the sealed set are reported without a claim: partly hidden hands (97) and hands with "
    "under 12 pixels showing (3, a camera limit)",
    "nobody there (P2-6)": "false alarms with nobody present: one-sided 95% upper bound <= 0.2% per picture "
    "(proposed), and no more than v4 on the same pictures (release rule 5); the longest run of consecutive "
    "alarm snapshots is reported (a pose that could hold the arm for good)",
    "closed loop (P2-7)": "0 reach-level failures in at least 299 reaches inside S with the robot moving: "
    "(a) contact with the robot moving faster than 10 mm/s, or (b) the hand inside S while the robot moves "
    "with no stop command within T_r = 0.2 s. Hands first seen already inside S are reported apart and, "
    "as the plan says, fail P2-7 while they occur (known weakness 3: the camera's view at the bench edge)",
    "update test (P2-8)": "release rules 1 to 6 of release_check.py, v4 and v5 on the same sealed pictures; "
    "rule 6 is the paired exact test (McNemar) on stop-zone hands, no significant loss at 95%",
    "one shot (section 4.4)": "the model under test is measured once on the sealed set; a later version "
    "needs a newly made sealed set or the notified body's agreement",
}

DEVIATIONS = [
    "The threshold procedure changed on 30 Nov 2026 after v3 had been measured on the test set (ties go to "
    "the lowest threshold; validation grew to val + val_extra; a cap on clear false alarms). It was "
    "recorded in results/v4_procedure.json before v4 was trained, but committed to git only on 1 Dec "
    "(9a1f834).",
    "release_check.py and nobody_scan.py differ from the SHA-256 in results/v4_procedure.json: on 2 Dec a "
    "path in their comments changed (docs/integration.md -> docs/details/integration.md). The code is "
    "unchanged (git diff 9a1f834 321c1f5).",
    "The 3,000-picture test split (jobs 4 to 7) was used to measure v1 to v5 and to choose between them, so "
    "it is not sealed. The sealed set comes from 12 new job seeds; seeds 8 to 19 are excluded because the "
    "v4 and v5 nobody-there runs used them.",
    "v5 was released by a documented deviation from release rule 1 (3 missed stop-zone hands against v4's "
    "2; the extra one is a hand under the arm with 1 pixel showing): docs/details/detector-results.md.",
    "Two ODD conditions have fewer than 299 stop-zone hands on the sealed set and are not claimed: partly "
    "hidden hands (97) and hands with under 12 pixels showing (3). Decided 4 Dec 2026: no more pictures are "
    "made for this phase.",
]

CHANGES_SINCE_V1 = [
    "provenance.py (new): the file lists, the git commit and code fingerprints written into every result; "
    "--procedure makes each final-test script refuse to run if anything listed changed since this record",
    "evaluate.py: --split sealed; --version (model and threshold from the signed registry); per-picture "
    "results; results by job and a job-cluster bootstrap; per-condition claim only at 299+ stop-zone hands "
    "(item 4)",
    "nobody_scan.py: --sealed, --workers (random numbers per job), --also (a second version on the same "
    "frames), results by job, longest alarm run, job-cluster bootstrap",
    "compare_runs.py: reaches inside S with the robot moving, stop-command delay, separation violations, "
    "reach-level failures with their bound, --total over several passes (item 4)",
    "release_check.py: rule 6, a paired exact test (McNemar) on stop-zone hands (item 6)",
    "run_guarded.py: provenance in every run and row; --procedure",
    "the signed record now also holds the sealed set's fingerprint and the SHA-256 of jobs 20 to 31's "
    "recordings",
]

SEALED_JOBS = list(range(20, 32))
FINAL_TEST = [
    "pixi run python data_manifest.py --check",
    "pixi run python evaluate.py --version v5 --split sealed --name sealed_v5 --current "
    "results/evaluation_v4.json --procedure results/procedure_v2.json",
    "pixi run python evaluate.py --version v4 --split sealed --name sealed_v4 --procedure "
    "results/procedure_v2.json",
    "pixi run python nobody_scan.py --version v5 --also v4 --sealed --workers 4 --name sealed_v5 "
    "--procedure results/procedure_v2.json",
    "pixi run python release_check.py results/evaluation_sealed_v4.json results/evaluation_sealed_v5.json "
    "--nobody results/nobody_sealed_v5__v4.json results/nobody_sealed_v5.json --out "
    "results/release_sealed_v5.json",
    "pixi run python run_guarded.py --hand person --detector yolo --version v5 --seeds 20 21 22 23 24 25 26 "
    "27 28 29 30 31 --workers 4 --rng 1 --name sealed_person_v5_r1 --procedure results/procedure_v2.json",
    "then passes with --rng 2, 3, ... (names sealed_person_v5_r2, ...) until the reaches inside S with the "
    "robot moving reach 299, at most 6 passes",
    "pixi run python compare_runs.py sealed_person_v5_r1 [sealed_person_v5_r2 ...] --total --out "
    "results/sealed_closed_loop.json",
]


def settings() -> dict:
    return {
        "threshold choice (evaluate.py)": {
            "thresholds tried": list(evaluate.THRESHOLDS),
            "max false alarms on validation": evaluate.MAX_FALSE_ALARMS,
            "clear false-alarm cap": f"current version's test rate + {evaluate.FALSE_CLEAR_SLACK / 2:.3f}",
            "validation splits": ["val", "val_extra"],
            "tie-break": "fewest misses on validation; ties -> lowest threshold",
            "model under test (--version)": "threshold and picture size from the signed registry",
            "stop-zone hands needed to claim a condition": evaluate.CLAIM_MIN_STOP,
            "job-cluster bootstrap": {
                "resamples": evaluate.BOOTSTRAP_RESAMPLES,
                "rng seed": evaluate.BOOTSTRAP_SEED,
            },
        },
        "release rules (release_check.py)": {
            "rule 3 slack (false alarms when clear)": release_check.FALSE_SLACK,
            "rule 4 slack (misses per condition)": release_check.CONDITION_SLACK,
            "rule 6 paired exact test, one-sided alpha": release_check.PAIRED_ALPHA,
            "rules": "1 no more missed stop-zone hands; 2 no more missed hands in any zone; 3 false "
            "alarms when "
            "clear at most 1 point higher; 4 at most 1 more miss in any condition; 5 no more false alarms "
            "with nobody there; 6 paired exact test (McNemar) on stop-zone hands, no significant loss at 95%",
        },
        "nobody there (nobody_scan.py)": {
            "snapshots": "every 2nd recorded snapshot (0.5 s apart), one lighting level each",
            "random numbers": "numpy default_rng([7, job seed]) per job",
            "job-cluster bootstrap": {
                "resamples": nobody_scan.BOOTSTRAP_RESAMPLES,
                "rng seed": nobody_scan.BOOTSTRAP_SEED,
            },
        },
        "separation distances (ssm.py)": {
            "v_hand m/s": ssm.V_HAND,
            "T_r s": round(ssm.T_REACT, 4),
            "T_s full s": round(ssm.stop_time(1.0), 4),
            "T_s reduced s": round(ssm.stop_time(G.SLOW), 4),
            "C m": ssm.HAND_ALLOWANCE,
            "Z_d m": ssm.Z_DEPTH,
            "Z_r m": ssm.Z_ROBOT,
            "v_robot full m/s": round(ssm.V_FULL, 4),
            "v_robot reduced m/s": round(ssm.V_SLOW, 4),
            "robot radius m": ssm.ROBOT_RADIUS,
            "payload radius m": ssm.PAYLOAD_RADIUS,
            "S full m": round(ssm.STOP_FULL, 4),
            "S reduced m": round(ssm.STOP_SLOW, 4),
            "warning m": round(ssm.WARNING, 4),
        },
        "guard (guard.py)": {
            "reduced speed": G.SLOW,
            "controlled-stop ramp s": G.STOP_RAMP,
            "slow-down ramp s": G.SLOW_RAMP,
            "clear before resuming s": G.CLEAR_FOR,
            "frames per s": G.FRAME_HZ,
            "latency s": G.LATENCY,
            "max frame age s": G.MAX_FRAME_AGE,
            "frozen frames": G.FROZEN_FRAMES,
            "detector budget s": G.DETECTOR_BUDGET,
            "measured-speed margin": G.MEASURED_MARGIN,
            "joint speed limits rad/s": list(G.Limits().joint_speed),
            "tool speed limit m/s": G.Limits().tool_speed,
        },
    }


def model_under_test(key: bytes) -> dict:
    reg = R.Registry(REGISTRY, key)  # raises if the registry's signature does not match
    entry = reg.models[reg.active]
    return {
        "registry sha256": sha256_file(REGISTRY),
        "registry signature": "verified",
        "active version": reg.active,
        "file": entry["file"],
        "sha256": entry["sha256"],
        "bytes": entry["bytes"],
        "settings": entry["settings"],
        "rollback version": next(
            (
                v
                for v in reversed(reg.data["history"])
                if v != reg.active and not reg.models[v].get("revoked")
            ),
            None,
        ),
    }


def data_version() -> dict:
    index = json.loads((HERE / "manifests" / "index.json").read_text())
    sealed = json.loads((HERE / "manifests" / "sealed" / "sealed.json").read_text())
    return {
        "splits": {s: v["fingerprint (sha256 of the csv)"] for s, v in index["splits"].items()},
        "model data fingerprints": {v: u["data fingerprint"] for v, u in index["model versions"].items()},
        "overlap check passed": index["overlap check (test vs development)"]["pass"],
        "sealed set": {
            k: sealed[k]
            for k in ("pictures", "job seeds", "fingerprint (sha256 of the csv)", "overlap check")
        },
        "sealed job recordings (sha256)": {
            f"seed{s}.npz": sha256_file(HERE / "data" / "jobs" / f"seed{s}.npz") for s in SEALED_JOBS
        },
    }


def write(name: str) -> int:
    key = keys.load()
    listed = PROCEDURE + SAFETY_CODE + PLAN + DATA_RECORDS
    dirty = uncommitted(listed)
    record = {
        "name": name,
        "written": datetime.now().isoformat(timespec="seconds"),
        "purpose": "test procedure fixed before the sealed test set (test plan P2-2) is first used",
        "binding rule": "the last record written before the sealed set's first use binds; after that, "
        "any change to "
        "a listed file is a deviation and is reported",
        "git commit": git("rev-parse", "HEAD"),
        "listed files with uncommitted changes": dirty,
        "model under test": model_under_test(key),
        "data version": data_version(),
        "sha256": fingerprints(),
        "settings": settings(),
        "pass criteria": PASS_CRITERIA,
        "deviations so far": DEVIATIONS,
        "changes since procedure_v1": CHANGES_SINCE_V1,
        "final test, in this order (each run once)": FINAL_TEST,
    }
    record["signature"] = keys.sign(key, R._canonical(record))
    out = HERE / "results" / f"{name}.json"
    if out.exists():
        print(f"{out.relative_to(HERE)} exists: a frozen record is never overwritten; use a new name")
        return 1
    out.write_text(json.dumps(record, indent=1) + "\n")
    n = sum(len(v) for v in record["sha256"].values())
    print(
        f"saved {out.relative_to(HERE)}: {n} files fingerprinted at {record['git commit'][:7]}; "
        f"model {record['model under test']['active version']}; signed"
    )
    if dirty:
        print(f"note: {len(dirty)} listed file(s) have uncommitted changes: {dirty}")
    return 0


def check(path: str) -> int:
    record = json.loads(Path(path).read_text())
    key = keys.load()
    ok_sig = keys.same(record.get("signature", ""), keys.sign(key, R._canonical(record)))
    print(f"signature: {'ok' if ok_sig else 'DOES NOT MATCH (record changed after it was written)'}")
    now = fingerprints()
    changed = [
        (g, f)
        for g, files in record["sha256"].items()
        for f, h in files.items()
        if now.get(g, {}).get(f) != h
    ]
    for g, f in changed:
        print(f"changed since {record['name']}: {f} ({g})")
    m = model_under_test(key)
    same_model = (
        m["sha256"] == record["model under test"]["sha256"]
        and m["settings"] == record["model under test"]["settings"]
    )
    print(f"model under test: {'same' if same_model else 'DIFFERENT: ' + m['active version']}")
    same_settings = settings() == record["settings"]
    print(f"settings: {'same' if same_settings else 'DIFFERENT'}")
    good = ok_sig and not changed and same_model and same_settings
    print(
        "procedure unchanged"
        if good
        else "procedure has changed: report it as a deviation or write a new record"
    )
    return 0 if good else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="procedure_v1", help="record name (results/<name>.json)")
    ap.add_argument(
        "--check", metavar="RECORD", help="compare the code, model and settings with a saved record"
    )
    a = ap.parse_args()
    sys.exit(check(a.check) if a.check else write(a.name))
