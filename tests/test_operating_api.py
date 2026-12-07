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


@pytest.mark.asyncio
async def test_dashboard_sensor_vectors_are_accepted_and_page_has_sensor_controls():
    """The page's webcam (64 values), microphone (32) and text (32) vectors are valid signals; the controls exist."""
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    runtime = NSAOperatingRuntime(PersistentCognitiveState(8), max_wait=0.005)
    app = create_app(runtime)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        page = (await client.get("/")).text
        assert all(tag in page for tag in ("toggleCam", "toggleMic", "sendText", "getUserMedia"))
        assert (await client.post("/runtime/start")).json() == {"lifecycle": "running"}
        for source, modality, n in (("webcam", "vision", 64), ("microphone", "audio", 32), ("keyboard", "text", 32)):
            r = await client.post("/signals", json={"source": source, "modality": modality, "values": [0.1] * n, "timestamp": 1.0, "salience": 0.5, "sequence": 0})
            assert r.status_code == 202, (source, r.text)
        await client.post("/runtime/stop")


@pytest.mark.asyncio
async def test_activity_feed_explains_each_processed_signal():
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    seen = []
    runtime = NSAOperatingRuntime(PersistentCognitiveState(8), max_wait=0.005, on_step=seen.append)      # an existing hook must keep working
    app = create_app(runtime)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/activity")).json() == []
        await client.post("/runtime/start")
        for i in range(5):
            await client.post("/signals", json={"source": "cam", "modality": "vision", "values": [0.1 * (i + 1)] * 4, "timestamp": 1.0 + i, "salience": 0.9, "sequence": i})
        for _ in range(100):
            rows = (await client.get("/activity")).json()
            if len(rows) >= 5:
                break
            await asyncio.sleep(0.02)
        await client.post("/runtime/stop")
    assert len(rows) == 5 and seen
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)
    r = rows[-1]
    assert {"source", "modality", "salience", "prediction_error", "novelty", "selected", "state_change", "text"} <= set(r) and r["source"] in r["text"]


@pytest.mark.asyncio
async def test_runtime_can_be_started_again_after_stop():
    pytest.importorskip("fastapi")
    import httpx

    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    app = create_app(NSAOperatingRuntime(PersistentCognitiveState(32), max_wait=0.002))
    sig = {"source": "cam", "modality": "vision", "values": [0.1] * 8, "timestamp": 1.0}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        for _ in range(2):
            assert (await c.post("/runtime/start")).json() == {"lifecycle": "running"}
            assert (await c.post("/signals", json=sig)).status_code == 202
            assert (await c.post("/runtime/stop")).json() == {"lifecycle": "stopped"}
