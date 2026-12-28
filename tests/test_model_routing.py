from nsa.cognition.system_one_runtime import SystemOneController
from nsa.core.state import CanonicalState


def test_one_model_may_fill_both_roles():
    assert SystemOneController().choose_model(CanonicalState(), ("small", "small")).selected_choice == "small"
