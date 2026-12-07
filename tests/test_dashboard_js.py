"""The page is a thin client now (perception, objects and audio run on the backend). It must still be valid JavaScript with no leftovers from the removed code."""
import re
import shutil
import subprocess

import pytest

pytest.importorskip("fastapi")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_dashboard_script_is_valid_javascript_without_removed_helpers(tmp_path):
    from nsa.server.operating_api import _DASHBOARD

    js = re.search(r"<script>(.*)</script>", _DASHBOARD, re.S).group(1)
    f = tmp_path / "dash.js"
    f.write_text(js)
    res = subprocess.run([shutil.which("node"), "--check", str(f)], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    for gone in ("analyseFrame", "analyseAudio", "objectEvents", "posName", "prevG", "fgHist", "eventMeta", "prevFrame"):
        assert gone not in js, gone
    for used in ("/frames", "/detections", "/audio"):
        assert used in js
