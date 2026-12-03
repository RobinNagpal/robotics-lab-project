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
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import evaluate
import guard as G
import keys
import registry as R
import release_check
import ssm

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# Scripts that make a number in the test report (data, rendering, measuring, comparing).
PROCEDURE = [
    "record_jobs.py",
    "render.py",
    "cameras.py",
    "scene_plus.py",
    "hand.py",
    "dataset.py",
    "data_manifest.py",
    "train_yolo.py",
    "evaluate.py",
    "nobody_scan.py",
    "release_check.py",
    "run_guarded.py",
    "compare_runs.py",
]
# The fixed safety code around the model: the thing under test.
SAFETY_CODE = [
    "detector.py",
    "box_zone.py",
    "zones.py",
    "ssm.py",
    "guard.py",
    "sensing.py",
    "safety_log.py",
    "registry.py",
    "keys.py",
]
PLAN = ["docs/3-testing/3.1-test-plan.md"]
DATA_RECORDS = ["manifests/index.json"]
REGISTRY = HERE / "models" / "registry.json"

PASS_CRITERIA = {
    "picture level (P2-5)": "missed stop-zone hands <= 1% per picture, one-sided 95% Clopper-Pearson "
    "upper bound, "
    "over the whole ODD; every condition reported with its own count and bound",
    "per condition (section 4.3)": "at least 299 stop-zone hands per condition; a condition whose point "
    "estimate is "
    "above the target is a finding even if its bound overlaps",
    "nobody there (P2-6)": "false alarms with nobody present no higher than the current released "
    "version (rule 5)",
    "closed loop (P2-7)": "0 reach-level failures in at least 299 reaches: (a) contact with the robot "
    "moving faster "
    "than 10 mm/s, or (b) the hand inside S while the robot moves with no stop command within "
    "T_r = 0.2 s",
    "update test (P2-8)": "release rules 1 to 5 of release_check.py, both versions on the same pictures",
    "one shot (section 4.4)": "the model under test is measured once on the sealed set; a later version "
    "needs a "
    "newly made sealed set or the notified body's agreement",
}

DEVIATIONS = [
    "The threshold procedure changed on 30 Nov 2026 after v3 had been measured on the test set (ties go "
    "to the "
    "lowest threshold; validation grew to val + val_extra; a cap on clear false alarms). It was recorded in "
    "results/v4_procedure.json before v4 was trained, but committed to git only on 1 Dec (9a1f834).",
    "release_check.py and nobody_scan.py differ from the SHA-256 in results/v4_procedure.json: on 2 Dec "
    "a path in "
    "their comments changed (docs/integration.md -> docs/details/integration.md). The code is unchanged "
    "(git diff 9a1f834 321c1f5).",
    "The 3,000-picture test split (jobs 4 to 7) was used to measure v1 to v5 and to choose between "
    "them, so it is "
    "not sealed. The sealed set comes from 12 new job seeds; seeds 8 to 19 are excluded because the v4 "
    "and v5 "
    "nobody-there runs used them.",
    "v5 was released by a documented deviation from release rule 1 (3 missed stop-zone hands against "
    "v4's 2; the "
    "extra one is a hand under the arm with 1 pixel showing): docs/details/detector-results.md.",
]

PLANNED_BEFORE_SEALED_USE = [
    "job-cluster bootstrap in evaluate.py and a separation-violation count in compare_runs.py (test "
    "plan item 4)",
    "a paired exact test in release_check.py (item 6)",
    "code fingerprints written into every result; the separation settings signed (item 10)",
    "these change listed files, so a new record (procedure_v2) is written after them and before the "
    "sealed set "
    "is first used",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def fingerprints() -> dict[str, dict[str, str]]:
    return {
        group: {f: sha256_file(HERE / f) for f in files}
        for group, files in (
            ("procedure scripts", PROCEDURE),
            ("safety code under test", SAFETY_CODE),
            ("test plan", PLAN),
            ("data records", DATA_RECORDS),
        )
    }


def settings() -> dict:
    return {
        "threshold choice (evaluate.py)": {
            "thresholds tried": list(evaluate.THRESHOLDS),
            "max false alarms on validation": evaluate.MAX_FALSE_ALARMS,
            "clear false-alarm cap": f"current version's test rate + {evaluate.FALSE_CLEAR_SLACK / 2:.3f}",
            "validation splits": ["val", "val_extra"],
            "tie-break": "fewest misses on validation; ties -> lowest threshold",
        },
        "release rules (release_check.py)": {
            "rule 3 slack (false alarms when clear)": release_check.FALSE_SLACK,
            "rule 4 slack (misses per condition)": release_check.CONDITION_SLACK,
            "rules": "1 no more missed stop-zone hands; 2 no more missed hands in any zone; 3 false "
            "alarms when "
            "clear at most 1 point higher; 4 at most 1 more miss in any condition; 5 no more false alarms "
            "with nobody there",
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
    return {
        "splits": {s: v["fingerprint (sha256 of the csv)"] for s, v in index["splits"].items()},
        "model data fingerprints": {v: u["data fingerprint"] for v, u in index["model versions"].items()},
        "overlap check passed": index["overlap check (test vs development)"]["pass"],
    }


def write(name: str) -> int:
    key = keys.load()
    listed = PROCEDURE + SAFETY_CODE + PLAN + DATA_RECORDS
    dirty = [
        line[3:]
        for line in git("status", "--porcelain", "--", *[f"v3-safety-demo/{f}" for f in listed]).splitlines()
    ]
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
        "planned changes before the sealed set is used": PLANNED_BEFORE_SEALED_USE,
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
