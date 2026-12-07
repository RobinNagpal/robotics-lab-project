"""The safety log: every safety decision, each entry chained to the one before by a hash.

Each entry is one line of JSON. Besides its own fields (time, frame number, model version, score, zone,
action, reason) it carries

- ``seq``: its place in the log (0, 1, 2, ...),
- ``prev``: the hash of the entry before it (64 zeros for the first),
- ``hash``: the SHA-256 of the entry itself, ``prev`` included.

So changing any entry changes its hash and breaks the next entry's ``prev``; deleting or inserting one breaks
``seq`` and ``prev``. Two things the chain alone cannot show, and how they are covered:

- **the end cut off**: the last hash (the "head") is kept somewhere else too, and ``verify(entries,
  head=...)`` checks it;
- **every hash after an edit recomputed** by someone who knows the method: given a ``key`` (``keys.py``), each
  hash is an HMAC-SHA256 under that secret key, so nobody without the key can write a valid entry.
  ``verify(entries, key=...)`` checks with the same key.

    log = SafetyLog("run.jsonl", key=keys.load())
    log.append(kind="detector", t=1.2, frame=12, model="perfect-1", score=1.0, zone="clear", action="run")
    problems = verify(read("run.jsonl"), head=log.head, key=keys.load())    # [] when nothing was changed

**Keeping and handing over** (test plan P3-4(c), P3-5; docs/details/log-retention.md):

- ``export(log, out)`` writes a log as a readable file (JSON, or CSV with the check beside it), with its
  chain check: what was checked (the key, the head), what was found, the source file's SHA-256. This is what
  an authority's request is answered with.
- ``expired(paths, keep_days)`` lists logs older than their keeping period: ``DECISIONS_KEEP_DAYS`` (one year
  after collection, for the safety decisions) or ``TRACE_KEEP_DAYS`` (five years, for the software version
  trace). A log's age runs from its last entry: the entry's own ``at`` time (UTC) if it has one, else the
  file's last-write time (the log is written line by line, so that is when its last entry was written).

    python safety_log.py export results/run/log_seed04.jsonl out.json --head <log_head from results.json>
    python safety_log.py export results/run/log_seed04.jsonl out.csv
    python safety_log.py expired results --days 365
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

import keys

GENESIS = "0" * 64
# How long logs are kept (Annex III 1.2.1): the safety decisions one year after collection (self-evolving
# (b)); the software version trace five years after upload (general (f)), leap days included.
DECISIONS_KEEP_DAYS = 365
TRACE_KEEP_DAYS = 5 * 365 + 2
# Columns first in a CSV export, in this order (when present); the rest follow by name, then the chain.
CSV_FIRST = ("seq", "t", "kind", "frame", "taken", "model", "score", "zone", "action", "reason", "event")
CSV_LAST = ("prev", "hash")


def _plain(v: Any) -> Any:
    """Plain JSON values: numpy numbers and arrays become Python ones; NaN and infinity become None."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return v if math.isfinite(v) else None
    if v is None or isinstance(v, str):
        return v
    return str(v)


def digest(entry: dict, key: bytes | None = None) -> str:
    """The hash of an entry, over every field but its own ``hash``, in a fixed key order: SHA-256, or
    HMAC-SHA256 under ``key`` when one is given.
    """
    body = {k: v for k, v in entry.items() if k != "hash"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if key is not None:
        return keys.sign(key, text)
    return hashlib.sha256(text.encode()).hexdigest()


class SafetyLog:
    """An append-only log, kept in memory and, if ``path`` is given, written line by line as it grows."""

    def __init__(self, path: str | Path | None = None, key: bytes | None = None):
        self.key = key
        self.entries: list[dict] = []
        self.head = GENESIS
        self.path = Path(path) if path else None
        self._file = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("w")

    def append(self, **fields: Any) -> dict:
        entry = {"seq": len(self.entries), **_plain(fields), "prev": self.head}
        entry["hash"] = digest(entry, self.key)
        self.head = entry["hash"]
        self.entries.append(entry)
        if self._file:
            self._file.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
            self._file.flush()
        return entry

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None

    def __enter__(self) -> SafetyLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify(entries: list[dict], head: str | None = None, key: bytes | None = None) -> list[str]:
    """What is wrong with the chain, in plain words; an empty list when every entry is as it was written.

    ``key``: the key the log was written with (None for a log written without one).
    """
    problems = []
    prev = GENESIS
    for i, e in enumerate(entries):
        if e.get("seq") != i:
            problems.append(f"entry {i}: numbered {e.get('seq')} (an entry before it was deleted or added)")
        if e.get("prev") != prev:
            problems.append(
                f"entry {i}: does not follow the entry before it (one was changed, deleted or added)"
            )
        if not keys.same(digest(e, key), str(e.get("hash"))):
            problems.append(f"entry {i}: its contents were changed after it was written")
        prev = e.get("hash")
    if head is not None and prev != head:
        problems.append(
            "the log's last entry is not the one recorded at the end of the run (cut short or replaced)"
        )
    return problems


# --- keeping and handing over ------------------------------------------------------------------------------


def last_written(path: str | Path) -> datetime:
    """When a log's last entry was written (UTC): its ``at`` field if it has one, else the file's mtime."""
    path = Path(path)
    last = None
    with path.open() as f:
        for line in f:
            if line.strip():
                last = line
    if last:
        try:
            at = json.loads(last).get("at")
        except (json.JSONDecodeError, AttributeError):
            at = None
        if isinstance(at, str):
            t = datetime.fromisoformat(at)
            return t if t.tzinfo else t.replace(tzinfo=UTC)
    return datetime.fromtimestamp(path.stat().st_mtime, UTC)


def _log_files(paths: Iterable[str | Path]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        out += sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    return out


def expired(
    paths: Iterable[str | Path], keep_days: float = DECISIONS_KEEP_DAYS, now: datetime | None = None
) -> list[dict]:
    """The logs (files, or every ``*.jsonl`` under the folders given) older than ``keep_days``: past their
    keeping period, so they may be deleted (after an export, if one is wanted). Oldest first.
    """
    now = now or datetime.now(UTC)
    out = []
    for f in _log_files(paths):
        when = last_written(f)
        age = now - when
        if age > timedelta(days=keep_days):
            out.append({"file": str(f), "last written": when.isoformat(), "age days": round(age.days, 1)})
    return sorted(out, key=lambda e: e["last written"])


def export(
    path: str | Path,
    out: str | Path,
    key: bytes | None = None,
    head: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Write the log at ``path`` as a readable file, with its chain check; return the check.

    ``out`` ending in ``.json``: one file, ``{"check": ..., "entries": [...]}``. Ending in ``.csv``: one row
    per entry (lists and nested values as JSON text), and the check beside it in ``<out stem>.check.json``.
    ``key``: the key the log was written with (its HMACs are checked); ``head``: the last hash recorded apart
    from the log (``log_head`` in the run's results), which shows whether the end was cut off.
    """
    path, out = Path(path), Path(out)
    entries = read(path)
    problems = verify(entries, head=head, key=key)
    check = {
        "source": str(path),
        "source sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "entries": len(entries),
        "first t": entries[0].get("t") if entries else None,
        "last t": entries[-1].get("t") if entries else None,
        "last hash in the log": entries[-1].get("hash") if entries else GENESIS,
        "checked with the key": key is not None,
        "checked against a head kept apart": head,
        "problems": problems,
        "chain ok": not problems,
        "last written": last_written(path).isoformat(),
        "exported at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        names = {k for e in entries for k in e}
        columns = [c for c in CSV_FIRST if c in names]
        columns += sorted(names - set(CSV_FIRST) - set(CSV_LAST)) + [c for c in CSV_LAST if c in names]
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(columns)
            for e in entries:
                w.writerow([_cell(e.get(c)) for c in columns])
        check["csv"] = str(out)
        out.with_suffix(".check.json").write_text(json.dumps(check, indent=1) + "\n")
    else:
        out.write_text(json.dumps({"check": check, "entries": entries}, indent=1) + "\n")
    return check


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True, separators=(",", ":"))
    return str(v)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="a log as readable JSON or CSV, with its chain check")
    e.add_argument("log")
    e.add_argument("out", help="ends in .json or .csv")
    e.add_argument("--head", default=None, help="the log's last hash recorded apart (results.json log_head)")
    e.add_argument("--no-key", action="store_true", help="a log written without the key")
    x = sub.add_parser("expired", help="logs older than their keeping period")
    x.add_argument("paths", nargs="+")
    x.add_argument("--days", type=float, default=DECISIONS_KEEP_DAYS)
    a = p.parse_args()
    if a.cmd == "export":
        check = export(a.log, a.out, key=None if a.no_key else keys.load(), head=a.head)
        print(json.dumps(check, indent=1))
    else:
        for row in expired(a.paths, a.days):
            print(json.dumps(row))


if __name__ == "__main__":
    main()
