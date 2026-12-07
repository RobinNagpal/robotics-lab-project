"""The model registry: the list of approved detector model files and their SHA-256 fingerprints.

A model is loaded only through ``Registry.read_approved``: it reads the file's bytes once, fingerprints those
bytes, and hands them back only if the fingerprint is an approved one. So the file checked is the file loaded
(nothing can swap it in between). A refused file raises ``UnapprovedModel`` and, given a safety log, the
attempt is logged.

The registry also says which approved version is in use (``active``) and keeps the order versions were made
active in, so an update can be rolled back to the version before it.

Each entry also holds the model's **settings** (its confidence threshold, its picture size): they change what
the safety function does as much as the weights do, so they are approved with them and cannot be changed
apart.

**Who and when** (test plan P3-5, new work item 11): every approve, activate, revoke and rollback, and every
refused one, adds an entry to the registry's ``trace``: the action, the version, the model's fingerprint,
when (UTC) and by whom. The trace is part of the signed file, so it cannot be edited without the key. The
operator's name comes from the ``by`` argument (``--by`` on the command line), else the ``SAFETY_OPERATOR``
environment variable, else the computer's login name; never from a secret. A registry written before the
trace existed still loads; its first saved change starts the trace with a note of the activations made
before (``history``), which have no who or when. The trace is kept five years after each upload
(``safety_log.TRACE_KEEP_DAYS``; docs/details/log-retention.md); ``trace_older_than`` lists entries past that.

**Data and separation settings** (test plan P3-9, P1-5): each entry can hold the model's **data fingerprint**
(``manifests/index.json``: the SHA-256 over the exact pictures it was trained, validated and tested on), so a
version traces to its data inside the signed file (``approve(..., data_fingerprint=)``, or ``record_data`` for an
entry approved before). The **separation settings** (``ssm.settings()``: hand speed, stop times, distances) change
what the safety function does as much as the model does, so they are approved in the registry too
(``approve_separation``), and ``check_separation`` refuses settings that differ from the approved ones (a run with
the real detector does not start; the refusal is logged). Both go into the trace.

Given a ``key`` (``keys.py``), the registry file is **signed** (HMAC-SHA256 over its whole contents). A
registry whose signature is missing or wrong is refused as a whole (``RegistryTampered``): editing the file by
hand to approve a model, or to change a threshold, does not work without the key.

    reg = Registry("models/registry.json", key=keys.load())
    reg.approve("models/detector_v1.pt", "v1", note="first release", settings={"threshold": 0.2})
    reg.activate("v1")
    blob, entry = reg.read_approved("models/detector_v1.pt", log)

From the command line:

    python registry.py models/registry.json approve models/detector_v1.pt v1 --note "first release" \
        --threshold 0.2 --imgsz 640 --by "A. Operator"
    python registry.py models/registry.json activate v1 --by "A. Operator"
    python registry.py models/registry.json rollback
    python registry.py models/registry.json show
    python registry.py models/registry.json trace            # who did what, when
    python registry.py models/registry.json record-data v5   # its data fingerprint, from manifests/index.json
    python registry.py models/registry.json approve-separation --by "A. Operator"   # ssm.settings() as they are
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import keys


class UnapprovedModel(RuntimeError):
    """A model file whose fingerprint is not in the registry (or whose version was revoked)."""


class RegistryTampered(UnapprovedModel):
    """The registry file's signature is missing or does not match its contents."""


def _canonical(data: dict) -> str:
    body = {k: v for k, v in data.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


OPERATOR_ENV = "SAFETY_OPERATOR"


def operator(by: str | None = None) -> str:
    """Who is acting: ``by``, else the ``SAFETY_OPERATOR`` environment variable, else the login name."""
    name = by or os.environ.get(OPERATOR_ENV) or getpass.getuser()
    name = " ".join(str(name).split())
    if not name:
        raise ValueError("no operator name: pass by=... or set SAFETY_OPERATOR")
    return name[:80]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def fingerprint(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def fingerprint_file(path: str | Path) -> str:
    return fingerprint(Path(path).read_bytes())


class Registry:
    def __init__(self, path: str | Path, key: bytes | None = None):
        self.path = Path(path)
        self.key = key
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if key is not None:
                signature = str(self.data.get("signature", ""))
                if not keys.same(signature, keys.sign(key, _canonical(self.data))):
                    raise RegistryTampered(
                        f"{self.path.name}: the signature does not match (changed by hand?)"
                    )
        else:
            self.data = {"models": {}, "active": None, "history": [], "trace": []}
        # A registry written before the trace existed: its first saved change starts the trace.
        self.trace_started = "trace" in self.data

    # --- what is in it
    # ---------------------------------------------------------------------------------------

    @property
    def models(self) -> dict[str, dict]:
        return self.data["models"]

    @property
    def active(self) -> str | None:
        return self.data["active"]

    @property
    def trace(self) -> list[dict]:
        """Who did what and when: every action on the registry, refused ones too, oldest first."""
        return self.data.get("trace", [])

    def trace_older_than(self, days: float, now: datetime | None = None) -> list[dict]:
        """The trace's entries older than ``days`` (for the retention check: five years for the trace)."""
        now = now or datetime.now(UTC)
        return [e for e in self.trace if now - datetime.fromisoformat(e["at"]) > timedelta(days=days)]

    def find(self, sha256: str) -> dict | None:
        """The approved entry with this fingerprint, if any."""
        for e in self.models.values():
            if e["sha256"] == sha256 and not e.get("revoked"):
                return e
        return None

    # --- changing it ---------------------------------------------------------------------------------------

    def save(self) -> None:
        if self.key is not None:
            self.data["signature"] = keys.sign(self.key, _canonical(self.data))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1) + "\n")

    def _record(self, action: str, version: str | None, by: str | None, **extra) -> dict:
        """Add an entry to the signed trace (saved with the next ``save``)."""
        if not self.trace_started:
            self.data["trace"] = [
                {
                    "at": utc_now(),
                    "by": operator(by),
                    "action": "trace started",
                    "version": None,
                    "note": "actions before this were recorded without who or when; "
                    f"activations until now, in order: {list(self.data.get('history', []))}",
                }
            ]
            self.trace_started = True
        entry = {"at": utc_now(), "by": operator(by), "action": action, "version": version, **extra}
        self.data["trace"].append(entry)
        return entry

    def _refuse(self, action: str, version: str | None, by: str | None, reason: str) -> str:
        """Record a refused action in the trace, save, and give back the reason (for the error raised)."""
        self._record(action, version, by, refused=reason)
        self.save()
        return reason

    def approve(
        self,
        model_path: str | Path,
        version: str,
        note: str = "",
        settings: dict | None = None,
        by: str | None = None,
        data_fingerprint: str | None = None,
    ) -> dict:
        blob = Path(model_path).read_bytes()
        if version in self.models:
            raise ValueError(
                self._refuse("approve", version, by, f"version {version!r} is already in the registry")
            )
        entry = {
            "version": version,
            "file": Path(model_path).name,
            "sha256": fingerprint(blob),
            "bytes": len(blob),
            "note": note,
            "settings": dict(settings or {}),
        }
        if data_fingerprint:
            entry["data fingerprint"] = data_fingerprint
        self.models[version] = entry
        self._record("approve", version, by, sha256=entry["sha256"], file=entry["file"], note=note)
        self.save()
        return entry

    def revoke(self, version: str, by: str | None = None) -> None:
        if version not in self.models:
            raise KeyError(self._refuse("revoke", version, by, f"no version {version!r} in the registry"))
        self.models[version]["revoked"] = True
        was_active = self.active == version
        if was_active:
            self.data["active"] = None
        self._record("revoke", version, by, sha256=self.models[version]["sha256"], was_active=was_active)
        self.save()

    def _activate(self, version: str) -> dict:
        e = self.models.get(version)
        if e is None or e.get("revoked"):
            raise UnapprovedModel(f"version {version!r} is not an approved model")
        self.data["active"] = version
        self.data["history"].append(version)
        return e

    def activate(self, version: str, by: str | None = None) -> None:
        before = self.active
        try:
            e = self._activate(version)
        except UnapprovedModel as err:
            raise UnapprovedModel(self._refuse("activate", version, by, str(err))) from None
        self._record("activate", version, by, sha256=e["sha256"], replaced=before)
        self.save()

    def rollback(self, by: str | None = None) -> str:
        """Make the version active before the current one active again, and return it."""
        history = self.data["history"]
        current = self.active
        earlier = [v for v in history if v != current and not self.models[v].get("revoked")]
        if not earlier:
            reason = "there is no earlier approved version to roll back to"
            raise UnapprovedModel(self._refuse("rollback", current, by, reason))
        e = self._activate(earlier[-1])
        self._record("rollback", earlier[-1], by, sha256=e["sha256"], replaced=current)
        self.save()
        return earlier[-1]

    def record_data(self, version: str, data_fingerprint: str, by: str | None = None) -> dict:
        """Add the data fingerprint to an entry approved without one. A different fingerprint already there is
        refused: the record of a model's data is never rewritten."""
        e = self.models.get(version)
        if e is None:
            raise KeyError(self._refuse("record data", version, by, f"no version {version!r} in the registry"))
        had = e.get("data fingerprint")
        if had and had != data_fingerprint:
            reason = f"version {version!r} already has data fingerprint {had[:12]}...; it is not rewritten"
            raise ValueError(self._refuse("record data", version, by, reason))
        e["data fingerprint"] = data_fingerprint
        self._record("record data", version, by, data_fingerprint=data_fingerprint)
        self.save()
        return e

    @property
    def separation(self) -> dict | None:
        """The approved separation settings and their fingerprint, or None if none were approved."""
        return self.data.get("separation")

    def approve_separation(self, settings: dict, by: str | None = None, note: str = "") -> dict:
        """Approve ``settings`` (``ssm.settings()``) as the separation settings; replaces any approved before."""
        before = self.separation
        entry = {"settings": dict(settings), "sha256": fingerprint(_canonical(dict(settings)).encode())}
        self.data["separation"] = entry
        self._record(
            "approve separation",
            None,
            by,
            sha256=entry["sha256"],
            replaced=before["sha256"] if before else None,
            note=note,
        )
        self.save()
        return entry

    def check_separation(self, settings: dict, log=None) -> dict:
        """The approved entry if ``settings`` are exactly the approved ones; else ``UnapprovedModel`` (logged
        if ``log`` is given), also when no separation settings were ever approved."""
        sha = fingerprint(_canonical(dict(settings)).encode())
        approved = self.separation
        if approved is None or approved["sha256"] != sha:
            if approved is None:
                reason = "no separation settings are approved in the registry"
            else:
                changed = sorted(
                    k
                    for k in set(settings) | set(approved["settings"])
                    if settings.get(k) != approved["settings"].get(k)
                )
                reason = f"separation settings differ from the approved ones: {', '.join(changed)}"
            if log is not None:
                log.append(kind="registry", action="refused", reason=reason, sha256=sha, file="ssm.settings()")
            raise UnapprovedModel(reason)
        if log is not None:
            log.append(kind="registry", action="separation ok", reason="", sha256=sha, file="ssm.settings()")
        return approved

    # --- loading -------------------------------------------------------------------------------------------

    def read_approved(self, model_path: str | Path, log=None) -> tuple[bytes, dict]:
        """The file's bytes and its registry entry, or ``UnapprovedModel`` (logged if ``log`` is given)."""
        blob = Path(model_path).read_bytes()
        sha = fingerprint(blob)
        entry = self.find(sha)
        if entry is None:
            reason = f"model file {Path(model_path).name} (sha256 {sha[:12]}...) is not an approved model"
            if log is not None:
                log.append(kind="registry", action="refused", reason=reason, sha256=sha, file=str(model_path))
            raise UnapprovedModel(reason)
        if log is not None:
            log.append(
                kind="registry",
                action="loaded",
                reason="",
                model=entry["version"],
                sha256=sha,
                file=str(model_path),
            )
        return blob, entry

    def read_active(self, models_dir: str | Path, log=None) -> tuple[bytes, dict]:
        """The active version's file, from ``models_dir``, checked as ``read_approved``."""
        if self.active is None:
            raise UnapprovedModel("no model version is active")
        blob, entry = self.read_approved(Path(models_dir) / self.models[self.active]["file"], log)
        if entry["version"] != self.active:
            raise UnapprovedModel(
                f"the active model's file holds version {entry['version']}, not {self.active}"
            )
        return blob, entry


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("registry")
    p.add_argument("--unsigned", action="store_true", help="no key: an unsigned registry (tests only)")
    who = argparse.ArgumentParser(add_help=False)
    who.add_argument(
        "--by", default=None, help=f"who is acting (default: ${OPERATOR_ENV}, else the login name)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("approve", parents=[who])
    a.add_argument("model")
    a.add_argument("version")
    a.add_argument("--note", default="")
    a.add_argument("--threshold", type=float, default=None, help="the detector's confidence threshold")
    a.add_argument("--imgsz", type=int, default=None, help="the picture size the detector runs at")
    sub.add_parser("activate", parents=[who]).add_argument("version")
    sub.add_parser("revoke", parents=[who]).add_argument("version")
    sub.add_parser("rollback", parents=[who])
    rd = sub.add_parser("record-data", parents=[who], help="add a version's data fingerprint (manifests/index.json)")
    rd.add_argument("version")
    rd.add_argument("--manifest", default=str(Path(__file__).parent / "manifests" / "index.json"))
    sep = sub.add_parser("approve-separation", parents=[who], help="approve ssm.settings() as they are now")
    sep.add_argument("--note", default="")
    sub.add_parser("show")
    sub.add_parser("trace", help="who did what, when (the signed trace)")
    args = p.parse_args()
    reg = Registry(args.registry, key=None if args.unsigned else keys.load())
    by = getattr(args, "by", None)
    match args.cmd:
        case "approve":
            settings = {
                k: v for k, v in (("threshold", args.threshold), ("imgsz", args.imgsz)) if v is not None
            }
            print(reg.approve(args.model, args.version, args.note, settings=settings, by=by))
        case "activate":
            reg.activate(args.version, by=by)
        case "revoke":
            reg.revoke(args.version, by=by)
        case "rollback":
            print("active:", reg.rollback(by=by))
        case "record-data":
            index = json.loads(Path(args.manifest).read_text())
            fp = index["model versions"][args.version]["data fingerprint"]
            reg.record_data(args.version, fp, by=by)
        case "approve-separation":
            import ssm

            reg.approve_separation(ssm.settings(), by=by, note=args.note)
        case "trace":
            for e in reg.trace:
                print(json.dumps(e))
            return
    print(json.dumps(reg.data, indent=1))


if __name__ == "__main__":
    main()
