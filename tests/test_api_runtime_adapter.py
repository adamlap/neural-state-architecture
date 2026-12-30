"""Contract tests for the explicit governed API execution seam."""

import pytest

from nsa.api import Engine, Settings
from nsa.api.engine import APIError


class Adapter:
    def __init__(self, result=None, error=None):
        self.result = result or {
            "id": "governed",
            "choices": [{"message": {"role": "assistant", "content": "governed"}}],
        }
        self.error = error
        self.calls = []

    def complete(self, request, *, session_id, mode):
        self.calls.append((request, session_id, mode))
        if self.error:
            raise self.error
        return self.result


class LegacyMustNotRun(Engine):
    def call(self, path, body=None):
        raise AssertionError("legacy upstream path must not run when governed adapter is configured")


def test_governed_adapter_receives_request_and_mode_without_legacy_fallback(tmp_path):
    adapter = Adapter()
    engine = LegacyMustNotRun(
        Settings(data_dir=tmp_path, model="legacy-model"),
        runtime_adapter=adapter,
    )

    reply = engine.chat(
        {"model": "caller-model", "messages": [{"role": "user", "content": "hello"}]},
        session="caller-controlled-session",
        mode="intelligence",
    )

    assert reply["id"] == "governed"
    request, session_id, mode = adapter.calls[0]
    assert request["model"] == "caller-model"
    assert session_id == "caller-controlled-session"
    assert mode == "intelligence"


def test_request_session_option_is_forwarded_but_not_authenticated(tmp_path):
    adapter = Adapter()
    engine = LegacyMustNotRun(Settings(data_dir=tmp_path), runtime_adapter=adapter)

    engine.chat({
        "messages": [{"role": "user", "content": "hello"}],
        "nsa": {"session": "untrusted-session", "mode": "performance"},
    })

    assert adapter.calls[0][1:] == ("untrusted-session", "performance")


def test_governed_adapter_failure_never_falls_back_to_upstream(tmp_path):
    adapter = Adapter(error=APIError(503, "governed runtime unavailable", "service_unavailable"))
    engine = LegacyMustNotRun(Settings(data_dir=tmp_path), runtime_adapter=adapter)

    with pytest.raises(APIError, match="governed runtime unavailable"):
        engine.chat({"messages": [{"role": "user", "content": "hello"}]})

    assert len(adapter.calls) == 1


def test_governed_adapter_streaming_is_projected_by_the_api_engine(tmp_path):
    adapter = Adapter()
    engine = LegacyMustNotRun(Settings(data_dir=tmp_path), runtime_adapter=adapter)

    result = engine.chat({
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
    })

    chunks = list(result)
    assert chunks[0]["choices"][0]["delta"]["content"] == "governed"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
