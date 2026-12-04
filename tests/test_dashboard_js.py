"""Browser-side perception logic (frame motion labels, object events) run under node with synthetic input. Skipped without node."""
import json
import re
import shutil
import subprocess

import pytest

pytest.importorskip("fastapi")
NODE = shutil.which("node")

HARNESS = r"""
const js = require('fs').readFileSync(0, 'utf8');
const document = {createElement: () => ({getContext: () => ({drawImage() {}, getImageData: () => ({data: cur})})})};
let cur = null;
const grab = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
eval(grab('const cv2=', 'let micStream') + grab('function posName', 'let objModel') + ';globalThis.analyseFrame=analyseFrame;globalThis.objectEvents=objectEvents;');
const frame = fn => { const d = new Uint8ClampedArray(768 * 4); for (let y = 0; y < 24; y++) for (let x = 0; x < 32; x++) { const v = fn(x, y), i = (y * 32 + x) * 4; d[i] = d[i+1] = d[i+2] = v; d[i+3] = 255 } return d };
const base = frame(() => 100), run = f => { cur = base; analyseFrame(); cur = f; return analyseFrame().label };
const out = {
  still: run(base), upperLeft: run(frame((x, y) => x < 10 && y < 8 ? 200 : 100)), lowerRight: run(frame((x, y) => x > 21 && y > 15 ? 200 : 100)),
  brighter: run(frame(() => 150)), whole: run(frame((x, y) => (x + y) % 2 ? 170 : 30)),
};
const st = {}, P = (cls, x, score = 0.9) => ({class: cls, score, bbox: [x, 100, 80, 200]}), W = 640, H = 480, lab = e => e.map(v => v.label + '|' + v.detail);
const seq = [];
seq.push(lab(objectEvents([P('person', 50)], st, W, H)));        // first sighting: not yet reported
seq.push(lab(objectEvents([P('person', 50)], st, W, H)));        // confirmed
seq.push(lab(objectEvents([P('person', 52)], st, W, H)));        // steady
seq.push(lab(objectEvents([P('person', 500)], st, W, H)));       // moved
seq.push(lab(objectEvents([P('person', 500), P('person', 100)], st, W, H)));  // a second one
seq.push(lab(objectEvents([P('cup', 300, 0.3), P('person', 500), P('person', 100)], st, W, H)));  // low-confidence ignored
for (let i = 0; i < 3; i++) seq.push(lab(objectEvents([], st, W, H)));
out.objects = seq;
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_browser_perception_logic():
    from nsa.server.operating_api import _DASHBOARD

    js = re.search(r"<script>(.*)</script>", _DASHBOARD, re.S).group(1)
    res = subprocess.run([NODE, "-e", HARNESS], input=js, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["still"] == "still scene" and out["upperLeft"] == "movement in the upper-left" and out["lowerRight"] == "movement in the lower-right"
    assert out["brighter"] == "lights got brighter" and out["whole"] == "scene changed completely"
    o = out["objects"]
    assert o[0] == [] and o[1] == ["person appeared|on the left"] and o[2] == [] and o[3] == ["person moved to the right|from the left"]
    assert o[4] == ["person appeared|now 2 in view"] and o[5] == []
    assert o[6] == [] and o[7] == [] and o[8] == ["person left|last seen on the right"]
