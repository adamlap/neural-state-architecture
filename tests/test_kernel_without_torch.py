"""K1: the safety kernel imports and decides without PyTorch (audit A-05)."""
import subprocess
import sys

PROGRAM = """
import sys
sys.modules["torch"] = None  # any import of torch now fails

from nsa.core.omega import (ProvenanceRecord, TeleologicalState, TemporalHorizonState,
                            UnifiedCognitiveState)
from nsa.core.safety_kernel import ImmutableSafetyKernel, KernelVerdict
from nsa.core.epistemic_types import EpistemicTier, EpistemicVector

omega = UnifiedCognitiveState(
    None, None, EpistemicVector(1, 0, 0, 1, 1, 1, 0.9, EpistemicTier.EMPIRICALLY_VALIDATED), None,
    ProvenanceRecord("r", "s", "h", 1.0), TemporalHorizonState(0, 1, 0.0), TeleologicalState("g", 0, 0),
)
result = ImmutableSafetyKernel().evaluate_transition(omega, "a", action_clearance=1.0, user_clearance_limit=0.0)
assert result.verdict is KernelVerdict.REJECT
"""


def test_kernel_decides_with_torch_unavailable():
    done = subprocess.run([sys.executable, "-c", PROGRAM], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr


def test_the_old_import_path_gives_the_same_types():
    from nsa import epistemic
    from nsa.core import epistemic_types

    for name in ("EpistemicTier", "EpistemicVector", "EpistemicEvidenceChannels",
                 "GroundingOperator", "DualAuthorityValidator"):
        assert getattr(epistemic, name) is getattr(epistemic_types, name)
