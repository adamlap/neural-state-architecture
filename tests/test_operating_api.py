"""Tests for the lightweight NSA local control API."""
import pytest


def test_operating_api_factory_and_routes():
    pytest.importorskip("fastapi")
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    app = create_app(NSAOperatingRuntime(PersistentCognitiveState(4)))
    paths = {route.path for route in app.routes}
    assert {"/", "/health", "/metrics", "/state", "/regions",
            "/runtime/start", "/runtime/stop", "/signals"} <= paths


def test_remote_api_requires_token_strength():
    pytest.importorskip("fastapi")
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    runtime = NSAOperatingRuntime(PersistentCognitiveState(4))
    with pytest.raises(ValueError, match="24 characters"):
        create_app(runtime, api_token="short")
