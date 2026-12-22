"""Durable intake journal state-machine and recovery tests."""
from __future__ import annotations

import json
import os
import stat

import pytest

from nsa.cce.intake import DurableIntakeJournal


def test_accept_is_fsynced_and_pending_order_survives_restart(tmp_path):
    path = tmp_path / "intake.jsonl"
    journal = DurableIntakeJournal(path)

    first = journal.accept({"observation": {"value": 1}, "items": (1, 2)})
    second = journal.accept({"observation": {"value": 2}})

    assert journal.pending() == (
        (first, {"observation": {"value": 1}, "items": [1, 2]}),
        (second, {"observation": {"value": 2}}),
    )
    restored = DurableIntakeJournal(path)
    assert restored.verify()[0]
    assert restored.pending() == journal.pending()


def test_claimed_input_is_reconciled_against_verified_trajectory_ids(tmp_path):
    path = tmp_path / "intake.jsonl"
    journal = DurableIntakeJournal(path)
    processed = journal.accept({"observation": "committed"})
    uncertain = journal.accept({"observation": "unknown"})
    journal.claim(processed)
    journal.claim(uncertain)

    restored = DurableIntakeJournal(path)
    assert restored.inflight_ids == (processed, uncertain)
    assert restored.pending() == ()

    unresolved = restored.reconcile({processed})

    assert unresolved == (uncertain,)
    assert restored.status(processed) == "processed"
    assert restored.status(uncertain) == "uncertain"
    assert restored.uncertain_ids == (uncertain,)
    assert restored.pending() == ()

    reopened = DurableIntakeJournal(path)
    assert reopened.status(processed) == "processed"
    assert reopened.status(uncertain) == "uncertain"
    assert reopened.verify()[0]


def test_uncertain_input_requires_explicit_resolution_before_retry(tmp_path):
    path = tmp_path / "intake.jsonl"
    journal = DurableIntakeJournal(path)
    retryable = journal.accept({"observation": "retry"})
    applied = journal.accept({"observation": "already applied"})
    journal.claim(retryable)
    journal.claim(applied)
    journal.reconcile(set())

    with pytest.raises(ValueError, match="outcome"):
        journal.resolve_uncertain(retryable, outcome="maybe")

    journal.resolve_uncertain(retryable, outcome="not_applied")
    journal.resolve_uncertain(applied, outcome="applied")

    assert journal.status(retryable) == "accepted"
    assert journal.status(applied) == "processed"
    assert journal.pending() == ((retryable, {"observation": "retry"}),)

    reopened = DurableIntakeJournal(path)
    assert reopened.pending() == journal.pending()
    assert reopened.status(applied) == "processed"
    reopened.claim(retryable)
    reopened.mark_processed(retryable)
    assert reopened.verify()[0]


def test_journal_rejects_tampered_records_and_invalid_state_transitions(tmp_path):
    path = tmp_path / "tampered.jsonl"
    journal = DurableIntakeJournal(path)
    intake_id = journal.accept({"observation": "safe"})
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["payload"]["observation"] = "tampered"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    valid, reason = journal.verify()
    assert not valid
    assert "record-hash mismatch" in reason
    with pytest.raises(ValueError, match="record-hash mismatch"):
        DurableIntakeJournal(path)

    clean = DurableIntakeJournal(tmp_path / "transitions.jsonl")
    accepted = clean.accept({"observation": "safe"})
    with pytest.raises(ValueError, match="not processable"):
        clean.mark_processed(accepted)
    with pytest.raises(ValueError, match="not in-flight"):
        clean.mark_uncertain(accepted)


def test_journal_rejects_non_json_and_non_finite_inputs_before_acknowledgement(tmp_path):
    journal = DurableIntakeJournal(tmp_path / "strict.jsonl")

    with pytest.raises(TypeError, match="non-JSON"):
        journal.accept({"observation": object()})
    with pytest.raises(ValueError, match="non-finite"):
        journal.accept({"observation": float("nan")})
    with pytest.raises(TypeError, match="keys must be strings"):
        journal.accept({"observation": {1: "not-json"}})

    assert journal.pending() == ()
    assert journal.verify()[0]


def test_requeue_preserves_fifo_position_at_new_acceptance_time(tmp_path):
    path = tmp_path / "fifo.jsonl"
    journal = DurableIntakeJournal(path)
    first = journal.accept({"n": 1})
    second = journal.accept({"n": 2})
    journal.claim(first)
    journal.reconcile(set())
    journal.resolve_uncertain(first, outcome="not_applied")
    third = journal.accept({"n": 3})

    assert [item[0] for item in journal.pending()] == [second, first, third]



@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode assertion")
def test_intake_journal_creates_private_file(tmp_path):
    path = tmp_path / "private-intake.jsonl"
    journal = DurableIntakeJournal(path)
    journal.accept({"observation": "private"})

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
