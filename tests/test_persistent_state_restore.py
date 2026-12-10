from nsa.normative.state import NormativeState
from nsa.runtime.cce_persistent_state import PersistentCognitiveState


def test_restore_brings_back_every_channel():
    saved = PersistentCognitiveState(4)
    saved.set_normative(NormativeState(values={"harm": 0.7, "sensitivity": 0.2}, confidence=0.5))
    saved.update_memory("seen", 2.0)
    restored = PersistentCognitiveState(4)
    restored.update_memory("stale", 1.0)

    restored.restore_from(saved)

    assert restored.normative == saved.normative
    saved.update_memory("later", 3.0)                         # the restored copy is its own
    assert restored._memory == {"seen": 2.0}
