"""Backend perception (nsa/sensory/vision.py) and the /frames endpoint."""
import base64

import numpy as np
import pytest

import nsa.runtime  # noqa: F401  (import order: avoids a pre-existing circular import)
from nsa.sensory.vision import VisionPerception, event_meta, thumbnail

W, H = 80, 60


def frame(fn):
    y, x = np.mgrid[0:H, 0:W]
    return np.clip(fn(x, y), 0, 255).astype(np.float32) / 255.0


BASE = frame(lambda x, y: np.full((H, W), 100))


def run(f):
    vp = VisionPerception()
    vp.analyse(BASE)
    return vp.analyse(f)


def bar(x0):
    return frame(lambda x, y: np.where((x >= x0) & (x < x0 + 15) & (y > 10) & (y < 50), 220, 100))


def test_regions_lights_and_scene_change():
    assert run(BASE)["label"] == "still scene"
    assert run(frame(lambda x, y: np.where((x < 26) & (y < 20), 200, 100)))["label"] == "movement in the upper-left"
    assert run(frame(lambda x, y: np.where((x > 53) & (y > 39), 200, 100)))["label"] == "movement in the lower-right"
    assert run(frame(lambda x, y: np.full((H, W), 150)))["label"] == "lights got brighter"
    assert run(frame(lambda x, y: np.where((x + y) % 2, 170, 30)))["label"] == "scene changed completely"


def test_waving_versus_a_steady_sweep():
    vp = VisionPerception()
    vp.analyse(BASE)
    for i in range(10):
        wave = vp.analyse(bar(8 if i % 2 else 55))
    assert wave["label"] == "repeated side-to-side movement"
    vp.reset()
    vp.analyse(BASE)
    for i in range(10):
        sweep = vp.analyse(bar(2 + i * 6))
    assert sweep["label"] != "repeated side-to-side movement" and "moving right" in sweep["detail"]


def test_thumbnail_and_event_meta():
    t = thumbnail(BASE)
    assert len(t) == 192 and abs(t[0] - (100 / 255 * 2 - 1)) < 0.01
    assert event_meta({"label": "lights got darker", "detail": "", "motion": 0.1})["discrete"] is True
    assert event_meta({"label": "movement in the centre", "detail": "", "motion": 0.1})["discrete"] is False


@pytest.mark.asyncio
async def test_frames_endpoint_publishes_a_signal_and_rejects_bad_frames():
    httpx = pytest.importorskip("httpx")
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    app = create_app(NSAOperatingRuntime(PersistentCognitiveState(192), max_wait=0.002))
    enc = lambda g: base64.b64encode((g * 255).astype(np.uint8).tobytes()).decode()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        await c.post("/runtime/start")
        assert (await c.post("/frames", json={"frame": enc(BASE), "timestamp": 1.0, "sequence": 0, "reset": True})).status_code == 202
        r = await c.post("/frames", json={"frame": enc(frame(lambda x, y: np.full((H, W), 150))), "timestamp": 1.2, "sequence": 1})
        assert r.status_code == 202 and r.json()["label"] == "lights got brighter"
        assert (await c.post("/frames", json={"frame": base64.b64encode(b"short").decode(), "timestamp": 1.4})).status_code == 422
        assert (await c.post("/frames", json={"frame": "!!notbase64", "timestamp": 1.4})).status_code == 422
        await c.post("/runtime/stop")


def test_object_tracker_matches_the_old_browser_logic():
    from nsa.sensory.objects import ObjectTracker
    tr, W, H = ObjectTracker(), 640, 480
    P = lambda cls, x, score=0.9: {"class": cls, "score": score, "bbox": [x, 100, 80, 200]}
    lab = lambda ev: [f"{e['label']}|{e['detail']}" for e in ev]
    seq = [lab(tr.events([P("person", 50)], W, H)), lab(tr.events([P("person", 50)], W, H)), lab(tr.events([P("person", 52)], W, H)), lab(tr.events([P("person", 500)], W, H)),
           lab(tr.events([P("person", 500), P("person", 100)], W, H)), lab(tr.events([P("cup", 300, 0.3), P("person", 500), P("person", 100)], W, H))]
    seq += [lab(tr.events([], W, H)) for _ in range(3)]
    assert seq[0] == [] and seq[1] == ["person appeared|on the left"] and seq[2] == [] and seq[3] == ["person moved to the right|from the left"]
    assert seq[4] == ["person appeared|now 2 in view"] and seq[5] == [] and seq[6] == [] and seq[7] == [] and seq[8] == ["person left|last seen on the right"]


def test_audio_labels():
    from nsa.sensory.audio import AudioPerception
    a = AudioPerception()
    assert a.analyse([0.0] * 32, 0.0)["label"] == "silence"
    assert a.analyse([0.9] * 6 + [0.01] * 26, 0.2)["label"] == "a sudden loud sound"
    a.avg = 0.2
    assert a.analyse([0.9] * 6 + [0.01] * 26, 0.2)["label"] == "voice-like sound"
    assert a.analyse([0.05] * 32, 0.3)["label"] == "loud sound"


@pytest.mark.asyncio
async def test_detections_and_audio_endpoints():
    httpx = pytest.importorskip("httpx")
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.operating_api import create_app

    app = create_app(NSAOperatingRuntime(PersistentCognitiveState(192), max_wait=0.002))
    det = {"predictions": [{"class": "person", "score": 0.9, "bbox": [50, 100, 80, 200]}], "width": 640, "height": 480}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        await c.post("/runtime/start")
        assert (await c.post("/detections", json={**det, "timestamp": 1.0})).json()["events"] == []
        assert (await c.post("/detections", json={**det, "timestamp": 1.7})).json()["events"] == [{"label": "person appeared", "detail": "on the left"}]
        r = await c.post("/audio", json={"bands": [0.0] * 32, "level": 0.0, "timestamp": 2.0})
        assert r.status_code == 202 and r.json()["label"] == "silence"
        assert (await c.post("/audio", json={"bands": [0.1] * 32, "level": 3.0, "timestamp": 2.1})).status_code == 422
        await c.post("/runtime/stop")
