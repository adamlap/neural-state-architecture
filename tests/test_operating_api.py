"""Tests for the lightweight NSA local control API."""
import asyncio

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


@pytest.mark.asyncio
async def test_authenticated_api_controls_runtime_and_serializes_state():
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    token = "test-token-" + ("x" * 32)
    runtime = NSAOperatingRuntime(PersistentCognitiveState(4), max_wait=0.005)
    app = create_app(runtime, api_token=token)
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/metrics")).status_code == 401
        assert (await client.get("/health", headers=headers)).status_code == 200
        state_response = await client.get("/state", headers=headers)
        assert state_response.status_code == 200
        assert len(state_response.json()["working"]) == 4

        started = await client.post("/runtime/start", headers=headers)
        assert started.status_code == 200
        published = await client.post(
            "/signals",
            headers=headers,
            json={
                "source": "camera-test",
                "modality": "vision",
                "values": [0.1, 0.2],
                "timestamp": 1.0,
                "salience": 0.9,
            },
        )
        assert published.status_code == 202
        await asyncio.sleep(0.03)
        metrics = await client.get("/metrics", headers=headers)
        assert metrics.json()["processed_events"] == 1
        regions = await client.get("/regions", headers=headers)
        assert regions.json()[0]["source"] == "camera-test"
        stopped = await client.post("/runtime/stop", headers=headers)
        assert stopped.status_code == 200
