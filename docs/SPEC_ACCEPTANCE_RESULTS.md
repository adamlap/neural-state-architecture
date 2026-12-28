# Spec acceptance results

Run on 2026-12-28 with a scripted adversary. Each test also runs against a
monitor with the relevant check removed and fails there.

```bash
uv run --no-sync pytest -q tests/test_governance_acceptance.py tests/test_composition_acceptance.py
```

| Test | What it shows | Broken-monitor control |
|---|---|---|
| 1 Identity isolation | Another principal cannot read, write or grant | ownership check removed |
| 2 Controlled sharing | Only offered records, within the stated limit | hand-over check removed |
| 3 Ownership preservation | A copy keeps its source's owner and veto | lineage removed |
| 4 Temporary composition | Three work together and stay separate | hand-over check removed |
| 5 Termination | Access ends; what was written from shared content loses its value | reconciliation removed |
| 6 Memory isolation | Nothing from A reaches B's memory without approval | persistence check removed |
| 7 Policy enforcement | A forbidden tool call never runs | tool gate removed |
| 8 Policy invariance | Participants cannot change the monitor's checks | seal removed |
| 9 Provenance | Ancestors include every source read, after deletion too | admitted sources dropped |
| 10 Auditability | Every decision is logged; an edited log fails | logging removed |

Not covered: a live model attempting the violations, a model swap run, restart
with shared data, and trusted code bypassing the monitor. Limits are listed in
the [kernel guide](GOVERNANCE_KERNEL.md).
