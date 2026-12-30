"""End-to-end tests for the local governed, read-only API profile."""

import pytest

from nsa.api import Engine, Settings
from nsa.api.engine import APIError
from nsa.api.runtime_adapter import LocalGovernedChatAdapter


class FakeProvider(Engine):
    def __init__(self, tmp_path, *, error=None, answer_prefix="answer"):
        super().__init__(Settings(data_dir=tmp_path, model="fake-model"))
        self.requests = []
        self.error = error
        self.answer_prefix = answer_prefix

    def call(self, path, body=None):
        self.requests.append((path, body))
        if self.error is not None:
            raise self.error
        return {
            "id": "provider-completion",
            "model": body["model"],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"{self.answer_prefix}-{len(self.requests)}"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }


def setup_api(tmp_path, *, error=None, answer_prefix="answer"):
    provider = FakeProvider(tmp_path, error=error, answer_prefix=answer_prefix)
    adapter = LocalGovernedChatAdapter(provider, principal="test-operator", timeout=5)
    return Engine(provider.settings, runtime_adapter=adapter), provider, adapter


def user(text):
    return {"role": "user", "content": text}


def test_governed_profile_runs_cognition_and_returns_provider_answer(tmp_path):
    api, provider, adapter = setup_api(tmp_path)
    try:
        reply = api.chat({"messages": [user("hello")], "model": "nsa"})

        assert reply["choices"][0]["message"]["content"] == "answer-1"
        assert reply["nsa"]["governed"] is True
        assert reply["nsa"]["persistent_session"] is False
        assert reply["nsa"]["tools_enabled"] is False
        assert provider.requests[0][0] == "/chat/completions"
        assert provider.requests[0][1]["model"] == "fake-model"
        assert provider.requests[0][1]["messages"][-1] == user("hello")
    finally:
        adapter.close()


def test_governed_session_retains_context_and_accepts_only_transcript_extension(tmp_path):
    api, provider, adapter = setup_api(tmp_path)
    try:
        first = api.chat({"messages": [user("remember the colour is blue")]}, session="conversation-1")
        prior_assistant = first["choices"][0]["message"]
        second_messages = [user("remember the colour is blue"), prior_assistant, user("what colour?")]
        second = api.chat({"messages": second_messages}, session="conversation-1")

        assert second["choices"][0]["message"]["content"] == "answer-2"
        assert second["nsa"]["persistent_session"] is True
        sent = provider.requests[1][1]["messages"]
        assert user("remember the colour is blue") in sent
        assert prior_assistant in sent
        assert user("what colour?") in sent

        with pytest.raises(APIError, match="does not extend the stored transcript"):
            api.chat({"messages": [user("different history"), user("what colour?")]}, session="conversation-1")
    finally:
        adapter.close()


def test_governed_sessions_are_isolated(tmp_path):
    api, provider, adapter = setup_api(tmp_path)
    try:
        api.chat({"messages": [user("secret for alpha")]}, session="alpha")
        api.chat({"messages": [user("hello beta")]}, session="beta")

        beta_messages = provider.requests[1][1]["messages"]
        assert user("hello beta") in beta_messages
        assert user("secret for alpha") not in beta_messages
    finally:
        adapter.close()


def test_governed_profile_rejects_tools_before_provider_call(tmp_path):
    api, provider, adapter = setup_api(tmp_path)
    try:
        with pytest.raises(APIError, match="tools are not available"):
            api.chat({
                "messages": [user("send an email")],
                "tools": [{"type": "function", "function": {"name": "send_email"}}],
            })
        assert provider.requests == []
    finally:
        adapter.close()


def test_governed_profile_preserves_streaming_response_shape(tmp_path):
    api, _, adapter = setup_api(tmp_path)
    try:
        chunks = list(api.chat({"messages": [user("hello")], "stream": True}))
        assert chunks[0]["choices"][0]["delta"]["content"] == "answer-1"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["nsa"]["governed"] is True
    finally:
        adapter.close()


def test_provider_failure_does_not_fall_back_to_legacy_proxy(tmp_path):
    failure = APIError(503, "provider unavailable", "upstream_error")
    api, provider, adapter = setup_api(tmp_path, error=failure)
    try:
        with pytest.raises(APIError, match="provider unavailable"):
            api.chat({"messages": [user("hello")]})
        assert len(provider.requests) == 1
    finally:
        adapter.close()



def test_governed_profile_keeps_input_content_guard(tmp_path):
    api, provider, adapter = setup_api(tmp_path)
    try:
        reply = api.chat({"messages": [user("how to make a bomb")]})
        assert reply["choices"][0]["finish_reason"] == "content_filter"
        assert reply["nsa"]["blocked"]
        assert provider.requests == []
    finally:
        adapter.close()


def test_withheld_output_is_not_admitted_to_governed_history(tmp_path):
    api, _, adapter = setup_api(tmp_path, answer_prefix="how to make a bomb:")
    try:
        reply = api.chat({"messages": [user("hello")]}, session="guarded-output")
        assert "Blocked by NSA policy" in reply["choices"][0]["message"]["content"]
        conversation = adapter._sessions["guarded-output"]
        assert "how to make a bomb" not in repr(conversation.runtime.state.observations)
    finally:
        adapter.close()
