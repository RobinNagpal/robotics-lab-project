"""Fast checks of the rule book, the job sheet and the failure maker (no simulation run)."""

from recovery import boss, faults
from recovery.jobsheet import JobSheet


def test_rules_have_unique_ids_and_text():
    ids = [r.id for r in boss.RULES]
    assert len(ids) == len(set(ids))
    assert boss.text("R15").startswith("R15:")
    assert "| R24 |" in boss.table_markdown()
    assert "| R26 |" in boss.table_markdown()


def test_every_case_uses_a_known_failure():
    for fault, target in faults.CASES.values():
        assert fault.kind in faults.KINDS
        assert 0 < target < 80


def test_job_sheet_defaults_match_the_earlier_steps():
    job = JobSheet()
    assert (job.target_pct, job.allowed_pct, job.max_fill_pct, job.hard_max_pct) == (50, 2, 80, 90)
    assert job.as_dict()["pour_off"] is True
