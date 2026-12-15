"""K1: a governance type name means one thing (audit A-03)."""
import ast
from collections import Counter
from pathlib import Path

NSA = Path(__file__).resolve().parents[1] / "nsa"
KERNEL_NAMES = ("AuditLog", "Capability", "CapabilityAuthority", "Decision", "ProvenanceRecord", "SecurityDecision")


def test_each_kernel_type_name_is_defined_once():
    defined = Counter(
        node.name
        for path in NSA.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef)
    )

    assert {name: defined[name] for name in KERNEL_NAMES} == {name: 1 for name in KERNEL_NAMES}
