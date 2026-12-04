import json
import math

import numpy as np

from safety_log import GENESIS, SafetyLog, read, verify


def make(path=None, n=5):
    log = SafetyLog(path)
    for i in range(n):
        log.append(
            kind="detector", t=0.1 * i, frame=i + 1, model="perfect-1", score=1.0, zone="clear", action="run"
        )
    return log


def test_untouched_log_verifies(tmp_path):
    log = make(tmp_path / "a.jsonl")
    log.close()
    entries = read(tmp_path / "a.jsonl")
    assert entries == log.entries
    assert entries[0]["prev"] == GENESIS
    assert verify(entries, head=log.head) == []


def test_edited_entry_is_found():
    log = make()
    entries = json.loads(json.dumps(log.entries))
    entries[2]["action"] = "slow"
    problems = verify(entries, head=log.head)
    assert any("entry 2" in p and "changed" in p for p in problems)


def test_edit_with_recomputed_hashes_is_found_by_the_head():
    from safety_log import digest

    log = make()
    entries = json.loads(json.dumps(log.entries))
    entries[1]["zone"] = "stop"
    prev = entries[0]["hash"]
    for e in entries[1:]:  # someone who knows the method rebuilds the chain
        e["prev"] = prev
        e["hash"] = digest(e)
        prev = e["hash"]
    assert verify(entries) == []  # the chain alone cannot see it
    assert verify(entries, head=log.head)  # the head kept elsewhere does


def test_deleted_entry_is_found():
    log = make()
    entries = [e for e in log.entries if e["seq"] != 2]
    problems = verify(entries, head=log.head)
    assert any("entry 2" in p for p in problems)


def test_inserted_entry_is_found():
    log = make()
    entries = list(log.entries)
    fake = dict(entries[1], action="run", seq=2)
    entries.insert(2, fake)
    assert verify(entries, head=log.head)


def test_cut_short_is_found_by_the_head():
    log = make()
    assert verify(log.entries[:-1]) == []
    assert verify(log.entries[:-1], head=log.head)


def test_numpy_and_nan_values_are_plain():
    log = SafetyLog()
    e = log.append(
        t=np.float64(1.5), frame=np.int64(3), score=float("nan"), pts=np.zeros(2), ok=np.bool_(True)
    )
    assert (
        e["t"] == 1.5
        and e["frame"] == 3
        and e["score"] is None
        and e["pts"] == [0.0, 0.0]
        and e["ok"] is True
    )
    assert verify(log.entries) == []
    assert not any(isinstance(v, float) and math.isnan(v) for v in e.values())


def test_keyed_log_needs_the_key(tmp_path):
    """A log written with a key: verifies with it; recomputing the hashes without the key is caught."""
    import hashlib
    import json as _json

    key, other = b"k" * 32, b"o" * 32
    log = SafetyLog(tmp_path / "keyed.jsonl", key=key)
    for i in range(5):
        log.append(kind="detector", t=i * 0.1, zone="clear", action="run")
    log.close()
    entries = read(tmp_path / "keyed.jsonl")
    assert verify(entries, head=log.head, key=key) == []
    assert verify(entries, head=log.head, key=other)  # the wrong key: nothing verifies
    # Someone without the key edits entry 2 and rebuilds every plain SHA-256 after it.
    entries[2]["action"] = "stop"
    prev = entries[1]["hash"]
    for e in entries[2:]:
        e["prev"] = prev
        body = {k: v for k, v in e.items() if k != "hash"}
        e["hash"] = hashlib.sha256(
            _json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        prev = e["hash"]
    assert verify(entries, key=key)


# --- export and retention (P3-4(c)) -------------------------------------------------------------------------


def keyed_log(path, key=b"k" * 32, n=5):
    log = SafetyLog(path, key=key)
    for i in range(n):
        extra = {"boxes": [[1.0, 2.0, 3.0, 4.0]]} if i == 2 else {}
        log.append(kind="detector", t=0.1 * i, frame=i + 1, zone="clear", action="run", score=1.0, **extra)
    log.close()
    return log


def test_export_json_carries_the_entries_and_the_chain_check(tmp_path):
    from safety_log import export

    key = b"k" * 32
    log = keyed_log(tmp_path / "run.jsonl", key)
    check = export(tmp_path / "run.jsonl", tmp_path / "out" / "run.json", key=key, head=log.head)
    assert check["chain ok"] and check["entries"] == 5 and check["checked with the key"]
    data = json.loads((tmp_path / "out" / "run.json").read_text())
    assert data["check"] == check
    assert verify(data["entries"], head=log.head, key=key) == []  # the export itself still verifies


def test_export_reports_a_changed_or_cut_short_log(tmp_path):
    from safety_log import export

    key = b"k" * 32
    log = keyed_log(tmp_path / "run.jsonl", key)
    lines = (tmp_path / "run.jsonl").read_text().splitlines()
    (tmp_path / "cut.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    check = export(tmp_path / "cut.jsonl", tmp_path / "cut.json", key=key, head=log.head)
    assert not check["chain ok"] and any("cut short" in p for p in check["problems"])
    edited = [json.loads(x) for x in lines]
    edited[1]["action"] = "stop"
    (tmp_path / "edited.jsonl").write_text("\n".join(json.dumps(e) for e in edited) + "\n")
    check = export(tmp_path / "edited.jsonl", tmp_path / "edited.csv", key=key, head=log.head)
    assert not check["chain ok"] and any("entry 1" in p for p in check["problems"])


def test_export_csv_is_one_row_per_entry_with_the_check_beside_it(tmp_path):
    import csv

    from safety_log import export

    key = b"k" * 32
    keyed_log(tmp_path / "run.jsonl", key)
    check = export(tmp_path / "run.jsonl", tmp_path / "run.csv", key=key)
    rows = list(csv.reader((tmp_path / "run.csv").open()))
    assert rows[0][:3] == ["seq", "t", "kind"] and rows[0][-2:] == ["prev", "hash"]
    assert len(rows) == 6
    boxes = rows[0].index("boxes")
    assert json.loads(rows[3][boxes]) == [[1.0, 2.0, 3.0, 4.0]] and rows[1][boxes] == ""
    assert json.loads((tmp_path / "run.check.json").read_text()) == check and check["chain ok"]


def test_expired_lists_logs_past_their_keeping_period(tmp_path):
    import os
    from datetime import UTC, datetime, timedelta

    from safety_log import DECISIONS_KEEP_DAYS, TRACE_KEEP_DAYS, expired, last_written

    now = datetime(2027, 6, 1, tzinfo=UTC)
    old = tmp_path / "a" / "old.jsonl"
    new = tmp_path / "a" / "new.jsonl"
    stamped = tmp_path / "b" / "stamped.jsonl"
    for p in (old, new):
        keyed_log(p)
    two_years = (now - timedelta(days=730)).timestamp()
    os.utime(old, (two_years, two_years))
    os.utime(new, (now.timestamp(), now.timestamp()))
    log = SafetyLog(stamped)
    log.append(kind="registry", action="loaded", at=(now - timedelta(days=400)).isoformat())
    log.close()  # its own time says 400 days, whatever the file's
    assert last_written(stamped) == now - timedelta(days=400)
    found = expired([tmp_path], DECISIONS_KEEP_DAYS, now=now)
    assert [os.path.basename(e["file"]) for e in found] == ["old.jsonl", "stamped.jsonl"]
    assert found[0]["age days"] == 730
    assert expired([tmp_path], TRACE_KEEP_DAYS, now=now) == []
    assert expired([new], DECISIONS_KEEP_DAYS, now=now) == []
