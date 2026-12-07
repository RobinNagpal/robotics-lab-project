import pytest

from detector import Detection, load
from registry import Registry, UnapprovedModel, fingerprint_file
from safety_log import SafetyLog, verify


@pytest.fixture
def files(tmp_path):
    v1 = tmp_path / "detector_v1.bin"
    v2 = tmp_path / "detector_v2.bin"
    v1.write_bytes(b"weights one")
    v2.write_bytes(b"weights two")
    return tmp_path, v1, v2


def test_approved_model_loads_and_is_logged(files):
    d, v1, _ = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1")
    log = SafetyLog()
    blob, entry = reg.read_approved(v1, log)
    assert blob == b"weights one" and entry["version"] == "v1"
    assert entry["sha256"] == fingerprint_file(v1)
    assert log.entries[-1]["action"] == "loaded" and log.entries[-1]["model"] == "v1"
    # The registry survives a reload from disk.
    assert Registry(d / "registry.json").models["v1"]["sha256"] == entry["sha256"]


def test_unknown_or_changed_model_is_refused_and_logged(files):
    d, v1, v2 = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1")
    log = SafetyLog()
    with pytest.raises(UnapprovedModel):
        reg.read_approved(v2, log)
    v1.write_bytes(b"weights one, retrained without approval")
    with pytest.raises(UnapprovedModel):
        reg.read_approved(v1, log)
    assert [e["action"] for e in log.entries] == ["refused", "refused"]
    assert all(e["kind"] == "registry" and e["sha256"] for e in log.entries)
    assert verify(log.entries, head=log.head) == []


def test_revoked_model_is_refused(files):
    d, v1, _ = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1")
    reg.activate("v1")
    reg.revoke("v1")
    assert reg.active is None
    with pytest.raises(UnapprovedModel):
        reg.read_approved(v1)
    with pytest.raises(UnapprovedModel):
        reg.activate("v1")


def test_update_and_rollback(files):
    d, v1, v2 = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1")
    reg.approve(v2, "v2")
    reg.activate("v1")
    reg.activate("v2")
    assert reg.read_active(d)[1]["version"] == "v2"
    assert reg.rollback() == "v1"
    assert Registry(d / "registry.json").active == "v1"
    assert reg.read_active(d)[0] == b"weights one"
    with pytest.raises(ValueError):
        reg.approve(v2, "v2")


def test_rollback_needs_an_earlier_version(files):
    d, v1, _ = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1")
    reg.activate("v1")
    with pytest.raises(UnapprovedModel):
        reg.rollback()


class Fake:
    def __init__(self, version):
        self.version = version

    def detect(self, frame):
        return Detection("clear", 0.9, self.version)


def test_detector_load_goes_through_the_registry(files):
    d, v1, v2 = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1")
    log = SafetyLog()
    det = load(v1, reg, log, lambda blob, version: Fake(version))
    assert det.version == "v1"
    with pytest.raises(UnapprovedModel):
        load(v2, reg, log, lambda blob, version: Fake(version))
    with pytest.raises(ValueError):
        load(v1, reg, log, lambda blob, version: Fake("v9"))
    assert [e["action"] for e in log.entries] == ["loaded", "refused", "loaded"]


def test_signed_registry_refuses_hand_edits(tmp_path):
    """Approving a model or changing its threshold by editing the file is refused without the key."""
    import json as _json

    from registry import RegistryTampered

    key = b"s" * 32
    model = tmp_path / "m.pt"
    model.write_bytes(b"weights")
    reg = Registry(tmp_path / "reg.json", key=key)
    reg.approve(model, "v1", settings={"threshold": 0.2, "imgsz": 640})
    assert Registry(tmp_path / "reg.json", key=key).models["v1"]["settings"]["threshold"] == 0.2
    data = _json.loads((tmp_path / "reg.json").read_text())
    data["models"]["v1"]["settings"]["threshold"] = 0.9
    (tmp_path / "reg.json").write_text(_json.dumps(data))
    with pytest.raises(RegistryTampered):
        Registry(tmp_path / "reg.json", key=key)


def test_load_passes_the_approved_settings(tmp_path):
    from detector import load

    reg = Registry(tmp_path / "reg.json")
    model = tmp_path / "m.pt"
    model.write_bytes(b"weights")
    reg.approve(model, "v1", settings={"threshold": 0.3})
    got = {}

    def build(blob, version, settings):
        got.update(settings)
        return type("D", (), {"version": version})()

    load(model, reg, SafetyLog(), build)
    assert got == {"threshold": 0.3}


# --- who and when (P3-5) ------------------------------------------------------------------------------------


def test_every_action_says_who_and_when_and_survives_a_restart(files, monkeypatch):
    from datetime import UTC, datetime

    import keys

    d, v1, v2 = files
    key = b"t" * 32
    monkeypatch.setenv("SAFETY_OPERATOR", "env operator")
    reg = Registry(d / "registry.json", key=key)
    reg.approve(v1, "v1", note="first", by="Ann")
    reg.approve(v2, "v2", by="Ann")
    reg.activate("v1", by="Bo")
    reg.activate("v2")  # no name given: from the environment
    reg.rollback(by="Cy")
    reg.revoke("v2", by="Cy")
    with pytest.raises(UnapprovedModel):
        reg.activate("v2", by="Dee")  # refused: revoked
    again = Registry(d / "registry.json", key=key)  # the restart: read back, signature checked
    trace = again.trace
    assert [(e["action"], e["version"], e["by"]) for e in trace] == [
        ("approve", "v1", "Ann"),
        ("approve", "v2", "Ann"),
        ("activate", "v1", "Bo"),
        ("activate", "v2", "env operator"),
        ("rollback", "v1", "Cy"),
        ("revoke", "v2", "Cy"),
        ("activate", "v2", "Dee"),
    ]
    assert "revoked" not in trace[0] and "not an approved model" in trace[-1]["refused"]
    assert trace[0]["sha256"] == fingerprint_file(v1) and trace[4]["replaced"] == "v2"
    for e in trace:
        assert abs((datetime.now(UTC) - datetime.fromisoformat(e["at"])).total_seconds()) < 60
    assert keys.same(again.data["signature"], reg.data["signature"])


def test_the_trace_cannot_be_edited_without_the_key(files):
    import json as _json

    from registry import RegistryTampered

    d, v1, _ = files
    key = b"t" * 32
    reg = Registry(d / "registry.json", key=key)
    reg.approve(v1, "v1", by="Ann")
    data = _json.loads((d / "registry.json").read_text())
    data["trace"][0]["by"] = "someone else"
    (d / "registry.json").write_text(_json.dumps(data))
    with pytest.raises(RegistryTampered):
        Registry(d / "registry.json", key=key)


def test_refused_approvals_and_rollbacks_are_in_the_trace(files):
    d, v1, _ = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1", by="Ann")
    with pytest.raises(ValueError):
        reg.approve(v1, "v1", by="Bo")
    reg.activate("v1", by="Ann")
    with pytest.raises(UnapprovedModel):
        reg.rollback(by="Bo")
    with pytest.raises(KeyError):
        reg.revoke("v9", by="Bo")
    refused = [(e["action"], e["by"]) for e in Registry(d / "registry.json").trace if "refused" in e]
    assert refused == [("approve", "Bo"), ("rollback", "Bo"), ("revoke", "Bo")]


def test_operator_name_comes_from_the_argument_the_environment_or_the_login(monkeypatch):
    import getpass

    from registry import operator

    monkeypatch.setenv("SAFETY_OPERATOR", "  Env   Op ")
    assert operator("Given") == "Given"
    assert operator() == "Env Op"
    monkeypatch.delenv("SAFETY_OPERATOR")
    assert operator() == getpass.getuser()


def test_an_old_registry_still_loads_and_its_first_change_starts_the_trace(files):
    import json as _json

    import keys
    from registry import _canonical

    d, v1, v2 = files
    key = b"t" * 32
    old = {
        "models": {"v1": {"version": "v1", "file": v1.name, "sha256": fingerprint_file(v1), "bytes": 11}},
        "active": "v1",
        "history": ["v1"],
    }
    old["signature"] = keys.sign(key, _canonical(old))  # as written before the trace existed
    (d / "registry.json").write_text(_json.dumps(old))
    reg = Registry(d / "registry.json", key=key)
    assert reg.active == "v1" and reg.trace == [] and reg.read_active(d)[0] == b"weights one"
    reg.approve(v2, "v2", by="Ann")
    trace = Registry(d / "registry.json", key=key).trace
    assert [e["action"] for e in trace] == ["trace started", "approve"]
    assert "['v1']" in trace[0]["note"]


def test_trace_entries_past_five_years_are_listed(files):
    from datetime import UTC, datetime, timedelta

    from safety_log import TRACE_KEEP_DAYS

    d, v1, _ = files
    reg = Registry(d / "registry.json")
    reg.approve(v1, "v1", by="Ann")
    assert reg.trace_older_than(TRACE_KEEP_DAYS) == []
    later = datetime.now(UTC) + timedelta(days=TRACE_KEEP_DAYS + 1)
    assert [e["action"] for e in reg.trace_older_than(TRACE_KEEP_DAYS, now=later)] == ["approve"]


# --- data fingerprint and separation settings (P3-9, P1-5) ---------------------------------------------------

SEP = {"v_hand": 2.0, "t_react": 0.2, "stop_full": 0.82}


def test_data_fingerprint_is_kept_and_never_rewritten(files):
    d, v1, v2 = files
    reg = Registry(d / "registry.json")
    assert reg.approve(v1, "v1", data_fingerprint="aa" * 32)["data fingerprint"] == "aa" * 32
    reg.approve(v2, "v2")
    reg.record_data("v2", "bb" * 32, by="tester")
    assert Registry(d / "registry.json").models["v2"]["data fingerprint"] == "bb" * 32
    reg.record_data("v2", "bb" * 32)  # the same again: fine
    with pytest.raises(ValueError):
        reg.record_data("v2", "cc" * 32)
    with pytest.raises(KeyError):
        reg.record_data("v9", "cc" * 32)
    actions = [(e["action"], e.get("refused") is not None) for e in reg.trace if e["action"] == "record data"]
    assert actions == [("record data", False), ("record data", False), ("record data", True), ("record data", True)]


def test_separation_settings_must_match_the_approved_ones(files):
    d, _, _ = files
    reg = Registry(d / "registry.json")
    log = SafetyLog()
    with pytest.raises(UnapprovedModel, match="no separation settings"):
        reg.check_separation(SEP, log)
    reg.approve_separation(SEP, by="tester")
    assert reg.check_separation(dict(SEP), log)["settings"] == SEP
    with pytest.raises(UnapprovedModel, match="stop_full"):
        reg.check_separation({**SEP, "stop_full": 0.7}, log)
    with pytest.raises(UnapprovedModel, match="extra"):
        reg.check_separation({**SEP, "extra": 1}, log)
    assert [e["action"] for e in log.entries] == ["refused", "separation ok", "refused", "refused"]
    assert verify(log.entries) == []
    assert [e["action"] for e in reg.trace][-1] == "approve separation"


def test_separation_settings_cannot_be_edited_without_the_key(files):
    import json

    d, _, _ = files
    key = b"k" * 32
    reg = Registry(d / "registry.json", key=key)
    reg.approve_separation(SEP)
    raw = json.loads((d / "registry.json").read_text())
    raw["separation"]["settings"]["stop_full"] = 0.5
    (d / "registry.json").write_text(json.dumps(raw))
    with pytest.raises(UnapprovedModel):  # RegistryTampered is an UnapprovedModel
        Registry(d / "registry.json", key=key)
