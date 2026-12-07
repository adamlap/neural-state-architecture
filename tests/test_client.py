import numpy as np
import pytest

import nsa.runtime  # noqa: F401
from nsa.client import NSAClient


def test_client_drives_the_whole_backend_pipeline_without_a_browser():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.runtime.operating_runtime import NSAOperatingRuntime
    from nsa.server.assistant import SensoryAssistant
    from nsa.server.operating_api import create_app

    class Stub:
        model = "stub"

        def generate(self, *a, **k):
            return "Something is moving."

    app = create_app(NSAOperatingRuntime(PersistentCognitiveState(192), max_wait=0.002), assistant=SensoryAssistant(Stub(), system1=True, spawn=lambda fn: fn()))
    with TestClient(app) as http:
        nsa = NSAClient(http=http)
        nsa.start()
        y, x = np.mgrid[0:60, 0:80]
        base = (95 + 30 * np.sin(x / 9) * np.cos(y / 7)).astype(np.uint8)
        assert nsa.frame(base)["label"] == "still scene"
        assert nsa.frame(np.clip(base.astype(int) + 60, 0, 255))["label"] == "lights got brighter"
        assert nsa.detections([{"class": "person", "score": 0.9, "bbox": [50, 100, 80, 200]}], 640, 480) == []
        assert nsa.audio([0.0] * 32, 0.0)["label"] == "silence"
        assert isinstance(nsa.thoughts(), list) and nsa.watch("person left")["accepted"]
        nsa.stop()
