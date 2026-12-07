"""Which code made a result: the git commit and the SHA-256 of every script and safety file (plan item 10).

Every result file of the test (``evaluate.py``, ``nobody_scan.py``, ``run_guarded.py``, ``release_check.py``,
``compare_runs.py``) carries ``provenance()``, so a number in the report can be traced to the exact code, the
separation settings and the frozen procedure record it was made under. ``require()`` is the gate for the final
test: given a signed procedure record, it refuses to start if any listed file, the model or the settings
changed since the record was written.

The file lists live here, not in ``freeze_procedure.py``, so result scripts can import them without importing
the freezer.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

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
    "provenance.py",
    "inject.py",
    "random_detector.py",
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
DATA_RECORDS = ["manifests/index.json", "manifests/sealed/sealed.json"]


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


def digest(obj) -> str:
    """One SHA-256 over a JSON-able object (sorted keys), to compare long lists at a glance."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def uncommitted(listed: list[str]) -> list[str]:
    """Listed files (relative to v3-safety-demo/) with changes not yet committed."""
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", *(f"v3-safety-demo/{f}" for f in listed)],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout  # not stripped: each line starts with two status letters, the first often a space
    return [line[3:] for line in status.splitlines() if line.strip()]


def provenance(procedure: str | None = None) -> dict:
    """The code and settings a result was made with. ``procedure``: the signed record it ran under, if any."""
    import ssm

    files = fingerprints()
    listed = [f for g in files.values() for f in g]
    dirty = uncommitted(listed)
    out = {
        "git commit": git("rev-parse", "HEAD"),
        "listed files with uncommitted changes": dirty,
        "code fingerprint (sha256 over the file list below)": digest(files),
        "separation settings (ssm.py)": ssm.settings(),
        "separation settings sha256": digest(ssm.settings()),
        "files": files,
    }
    if procedure:
        record = json.loads(Path(procedure).read_text())
        out["procedure record"] = {
            "file": str(Path(procedure).resolve()),
            "name": record["name"],
            "sha256": sha256_file(Path(procedure)),
            "matches": files == record["sha256"],
        }
    return out


def require(procedure: str) -> None:
    """Refuse to run unless the code, the model and the settings are exactly those of the signed record."""
    import freeze_procedure

    if freeze_procedure.check(procedure) != 0:
        raise SystemExit(f"the procedure changed since {procedure}: not running the final test")
