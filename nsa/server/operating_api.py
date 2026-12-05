"""Local HTTP control plane and lightweight live dashboard for NSA.

Bind to loopback by default. If exposed beyond localhost, configure a strong
bearer token and place the service behind TLS and an authenticated network edge.
This API accepts numeric feature vectors; device capture adapters are separate.
"""
from __future__ import annotations

import hmac
from pathlib import Path
from collections import deque
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from nsa.runtime.operating_runtime import NSAOperatingRuntime, RuntimeLifecycle
from nsa.sensory.signals import Modality, NeuralSignal


class SignalInput(BaseModel):
    source: str = Field(min_length=1, max_length=128)
    modality: Modality
    values: list[float] = Field(min_length=1, max_length=65536)
    timestamp: float
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    salience: float = Field(default=0.5, ge=0.0, le=1.0)
    sequence: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict, max_length=16)


class ThinkingInput(BaseModel):
    enabled: bool


class WatchInput(BaseModel):
    phrase: str = Field(min_length=1, max_length=80)


class ClientLog(BaseModel):
    kind: str = Field(min_length=1, max_length=40)
    data: Any = None


class SnapshotInput(BaseModel):
    data: str = Field(max_length=600_000)


class AskInput(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return value



def _describe(e: dict[str, Any]) -> str:
    """One plain-language sentence for an activity entry (rule based; no model involved)."""
    head = f"{e['source']} saw: {e['label']}" + (f" ({e['detail']})" if e.get("detail") else "") if e.get("label") else f"{e['source']} ({e['modality']})"
    why = []
    if e["novelty"] >= 0.5:
        why.append("a pattern it has not seen before")
    if e["prediction_error"] >= 0.5:
        why.append("something it did not predict")
    if e["salience"] >= 0.7 and not why:
        why.append("a high-importance signal")
    cause = " and ".join(why) if why else "a routine, well-predicted signal"
    if e["selected"]:
        moved = f" and moved the internal state by {e['state_change']:.3f}" if e["state_change"] is not None else ""
        if not why:
            return f"{head}: {cause}; attention was not scarce in this batch, so it was still passed on{moved}."
        return f"{head}: {cause}; it won attention (rank {e['rank']}){moved}."
    return f"{head}: {cause}; not important enough to win attention, so it was processed locally only."


def _install_activity_log(runtime: NSAOperatingRuntime, size: int = 300, assistant: Any = None, debug: Any = None):
    """Record, per processed event, what the core made of it; returns (deque, next_id getter). Chains any existing ``on_step`` hook."""
    log: deque = deque(maxlen=size)
    counter = [0]
    previous = runtime.on_step

    def tap(step):
        selected_feedback = iter(step.feedback)
        uncertainty = float(runtime.snapshot().uncertainty)
        obs = {id(o.signal): o for o in step.sensory.observations}
        for att in step.sensory.attention:
            sig = att.candidate.signal
            fb = next(selected_feedback, None) if att.selected else None
            counter[0] += 1
            entry = {"id": counter[0], "t": sig.timestamp, "source": sig.source, "modality": sig.modality.value, "salience": float(sig.salience),
                     "prediction_error": float(att.candidate.prediction_error), "novelty": float(att.candidate.novelty), "score": float(att.score),
                     "rank": int(att.rank), "selected": bool(att.selected), "state_change": float(fb.clipped_norm) if fb is not None else None, "uncertainty": uncertainty}
            meta = sig.metadata or {}
            label = meta.get("label")
            if isinstance(label, str) and label.strip():
                entry["label"] = label.strip()[:120]
                entry["detail"] = str(meta.get("detail", ""))[:160]
                entry["amount"] = float(meta["amount"]) if isinstance(meta.get("amount"), (int, float)) else 0.0
                entry["discrete"] = bool(meta.get("discrete", False))
            entry["text"] = _describe(entry)
            log.append(entry)
            if debug is not None and (entry.get("label") != "still scene" or debug.sample_still()):
                debug.write("signal", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in entry.items() if k not in ("text", "id")})
            if assistant is not None and "label" in entry:
                assistant.record(entry)
        return previous(step) if previous is not None else None

    runtime.on_step = tap
    return log


def create_app(runtime: NSAOperatingRuntime, *, api_token: str | None = None, assistant: Any = None, debug: Any = None) -> FastAPI:
    """Create an API around an existing runtime; does not start it automatically."""
    if api_token is not None and len(api_token) < 24:
        raise ValueError("api_token must contain at least 24 characters")

    app = FastAPI(title="NSA Local Control", version="0.1.0")
    activity_log = _install_activity_log(runtime, assistant=assistant, debug=debug)
    if assistant is not None:
        assistant.debug = debug

    def authorize(authorization: str | None) -> None:
        if api_token is None:
            return
        expected = f"Bearer {api_token}"
        if authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing bearer token")

    @app.get("/health")
    def health(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        metrics = runtime.metrics()
        return {"status": "ok", "lifecycle": metrics.lifecycle.value}

    @app.get("/metrics")
    def metrics(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        return _jsonable(runtime.metrics())

    @app.get("/state")
    def state(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        return _jsonable(runtime.snapshot())

    @app.get("/activity")
    def activity(since: int = 0, limit: int = 60, authorization: str | None = Header(default=None)) -> list[dict[str, Any]]:
        """What the core made of each recent event: how unexpected/novel it was, whether it won attention, and how far it moved the state."""
        authorize(authorization)
        return [e for e in list(activity_log) if e["id"] > since][-max(1, min(limit, 300)):]

    @app.get("/assistant")
    def assistant_status(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Whether a language model is attached, and the sensor log it will read."""
        authorize(authorization)
        return assistant.status() if assistant is not None else {"enabled": False, "log": []}

    @app.get("/thoughts")
    def thoughts(since: int = 0, authorization: str | None = Header(default=None)) -> list[dict[str, Any]]:
        """Thoughts the language model produced on its own when the core was startled (newest last)."""
        authorize(authorization)
        return assistant.thoughts_since(since) if assistant is not None else []

    @app.post("/assistant/thinking")
    def set_thinking(body: ThinkingInput, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        authorize(authorization)
        if assistant is None:
            raise HTTPException(status_code=503, detail="No language model is attached.")
        assistant.autonomous = body.enabled
        return {"autonomous": assistant.autonomous}

    @app.post("/watches")
    def add_watch(body: WatchInput, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Ask the sensory core to pay extra attention to events whose label matches this phrase."""
        authorize(authorization)
        if assistant is None:
            raise HTTPException(status_code=503, detail="No language layer is attached.")
        result = assistant.add_watch(body.phrase, by="user")
        if not result["accepted"]:
            raise HTTPException(status_code=422, detail=result["reason"])
        return result

    @app.post("/teach")
    def teach(body: WatchInput, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Name what is happening right now so System 1 recognises it next time without the model."""
        authorize(authorization)
        if assistant is None or not hasattr(assistant, "teach"):
            raise HTTPException(status_code=503, detail="No language layer is attached.")
        try:
            return assistant.teach(body.phrase)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    @app.delete("/watches/{watch_id}")
    def remove_watch(watch_id: int, authorization: str | None = Header(default=None)) -> dict[str, bool]:
        authorize(authorization)
        return {"removed": assistant is not None and assistant.remove_watch(watch_id)}

    @app.post("/debug/client")
    def debug_client(body: ClientLog, authorization: str | None = Header(default=None)) -> dict[str, bool]:
        """Browser-side perception summaries and JavaScript errors, written to the session log."""
        authorize(authorization)
        if debug is not None:
            debug.write("client_" + body.kind[:30], **{"data": body.data})
        return {"logged": debug is not None}

    @app.post("/debug/snapshot")
    def debug_snapshot(body: SnapshotInput, authorization: str | None = Header(default=None)) -> dict[str, str]:
        """Save one small webcam JPEG on this computer (only when the user presses the button)."""
        authorize(authorization)
        if debug is None:
            raise HTTPException(status_code=503, detail="Debug logging is off (--no-debug-log).")
        try:
            return {"path": debug.save_snapshot(body.data)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/debug/tail")
    def debug_tail(n: int = 100, authorization: str | None = Header(default=None)) -> list[str]:
        authorize(authorization)
        return debug.tail(n) if debug is not None else []

    @app.get("/version")
    def version() -> dict[str, str]:
        """Hash of the page; in --dev mode the page reloads itself when this changes."""
        import hashlib
        return {"page": hashlib.sha1(_DASHBOARD.encode()).hexdigest()[:12]}

    @app.post("/ask")
    def ask(body: AskInput, authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Ask the language model about what the sensors reported (a plain ``def``: runs in a worker thread, never blocks the sensory loop)."""
        authorize(authorization)
        if assistant is None:
            raise HTTPException(status_code=503, detail="No language model is attached. Start the server without --no-assistant.")
        try:
            return assistant.ask(body.question)
        except Exception as exc:  # model server down, model missing, timeout
            raise HTTPException(status_code=502, detail=f"The language model could not answer: {exc}") from exc

    @app.get("/regions")
    def regions(authorization: str | None = Header(default=None)) -> list[dict[str, Any]]:
        authorize(authorization)
        return _jsonable(runtime.region_snapshots())

    @app.post("/runtime/start")
    async def start(authorization: str | None = Header(default=None)) -> dict[str, str]:
        authorize(authorization)
        if runtime.lifecycle is RuntimeLifecycle.READY:
            runtime.start()
        elif runtime.lifecycle is not RuntimeLifecycle.RUNNING:
            raise HTTPException(status_code=409, detail="Runtime was stopped; stopping is permanent for this process. Restart the server to run again.")
        return {"lifecycle": runtime.lifecycle.value}

    @app.post("/runtime/stop")
    async def stop(authorization: str | None = Header(default=None)) -> dict[str, str]:
        authorize(authorization)
        await runtime.stop()
        return {"lifecycle": runtime.lifecycle.value}

    @app.post("/signals", status_code=202)
    async def publish(
        signal: SignalInput,
        authorization: str | None = Header(default=None),
    ) -> dict[str, int]:
        authorize(authorization)
        salience, metadata = signal.salience, dict(signal.metadata)
        if assistant is not None and isinstance(metadata.get("label"), str):
            watch = assistant.match_watch(metadata["label"], str(metadata.get("detail", "")))
            if watch is not None:                       # a watch raises attention for matching events: the model's request steers the sensory core
                salience, metadata["watched"] = max(salience, 0.95), watch["phrase"]
        try:
            typed = NeuralSignal(
                source=signal.source,
                modality=signal.modality,
                values=tuple(signal.values),
                timestamp=signal.timestamp,
                confidence=signal.confidence,
                salience=salience,
                sequence=signal.sequence,
                metadata=metadata,
            )
            accepted = runtime.publish(typed)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"accepted_subscribers": accepted}

    @app.get("/")
    def dashboard():
        from fastapi.responses import HTMLResponse
        return HTMLResponse(_DASHBOARD)

    return app


_DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NSA Local Control</title><style>
:root{color-scheme:dark;--bg:#10151d;--card:#1b2634;--line:#344456;--txt:#e8eef6;--dim:#9eafc2;--ok:#5fd38d;--warn:#f2c14e;--bad:#ff8f8f;--acc:#6cb6ff}
*{box-sizing:border-box}body{font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--txt);max-width:1000px;margin:28px auto;padding:0 18px}
h1{font-size:26px;margin:0}h2{font-size:17px;margin:26px 0 4px}p.sub{color:var(--dim);margin:4px 0 16px}
.banner{border-radius:12px;padding:16px 18px;border:1px solid var(--line);background:var(--card);display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.dot{width:14px;height:14px;border-radius:50%;background:var(--dim);flex:none}.banner b{font-size:18px}.banner .why{color:var(--dim);flex:1;min-width:240px}
button{font:inherit;padding:9px 16px;border-radius:8px;border:1px solid var(--line);background:#24344a;color:var(--txt);cursor:pointer}
button:hover:not(:disabled){background:#2d4260}button:disabled{opacity:.4;cursor:not-allowed}button.go{background:#1f6f43;border-color:#2c8f58}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-top:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}.card .k{color:var(--dim);font-size:13px}
.card .v{font-size:26px;font-weight:650;margin:2px 0}.card .d{color:var(--dim);font-size:12.5px}
.row{display:flex;align-items:center;gap:10px;margin:5px 0;font-size:13px}.row .n{width:84px;color:var(--dim);flex:none}
.bar{flex:1;height:10px;background:#0d131b;border-radius:5px;position:relative;overflow:hidden}.bar i{position:absolute;top:0;bottom:0;border-radius:5px}
.row .num{width:52px;text-align:right;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line)}th{color:var(--dim);font-weight:500}
.empty{color:var(--dim);padding:10px 0}.err{color:var(--bad)}details{margin-top:22px;color:var(--dim)}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
input{font:inherit;background:#0d131b;color:var(--txt);border:1px solid var(--line);border-radius:6px;padding:6px 8px}
.feed-row{display:grid;grid-template-columns:62px 1fr 150px;gap:10px;align-items:center;padding:7px 10px;border-left:4px solid var(--line);background:var(--card);border-radius:6px;margin-bottom:5px;font-size:13.5px}.feed-row.sel{border-left-color:var(--ok)}.feed-row.ign{opacity:.62}.tag{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--dim)}.mini{display:flex;gap:6px;align-items:center;font-size:11.5px;color:var(--dim)}.mini .bar{height:6px;width:60px;flex:none}@media(max-width:640px){.feed-row{grid-template-columns:1fr}}
</style></head><body>
<h1>Neural State Architecture</h1>
<p class="sub">A live view of the signal-processing core. It takes in numeric signals (vision, audio, text&hellip;), decides which ones matter, and updates an internal state. It does not run a language model.</p>
<div class="banner"><div class="dot" id="dot"></div><div><b id="life">Connecting&hellip;</b></div><div class="why" id="why"></div>
<button class="go" id="bStart" onclick="control('start')">Start</button><button id="bTest" onclick="testSignals()">Send 20 test signals</button><button id="bStop" onclick="control('stop')">Stop for good</button></div>
<div id="note" class="empty"></div>
<h2>Live sensors</h2><p class="sub">Turn on your webcam or microphone, or type text. The browser reduces what it sees and hears to small lists of numbers and sends only those; no image or sound ever leaves this page. The runtime must be running.</p>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(280px,1fr))">
<div class="card"><div class="k">Webcam &rarr; vision</div><div id="vwrap" style="position:relative;display:none;margin:8px 0"><video id="vid" muted playsinline style="width:100%;border-radius:8px;display:block;background:#000"></video><canvas id="ovl" width="320" height="240" style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none"></canvas></div><div class="d">5 frames per second at 80&times;60. Each frame is compared with the previous one and with a slowly learned background, so the core is told in words where things moved (position, size, direction), repeated side-to-side motion (waving), brightness jumps and scene changes. The overlay shows what it detects: orange = changing cells, green box = the foreground object. It also gets a 16&times;12 grayscale thumbnail as numbers.</div><p><button id="bCam" onclick="toggleCam()">Start webcam</button> <button onclick="saveSnapshot()" title="Writes one small JPEG to logs/operating/snapshots on this computer so it can be inspected while tuning">Save debug snapshot</button> <span class="d" id="camInfo"></span></p></div>
<div class="card"><div class="k">Microphone &rarr; audio</div><div class="bar" style="height:14px;margin:12px 0"><i id="lvl" style="left:0;width:0;background:var(--ok)"></i></div><div class="d">32 frequency bands, 10 per second, labelled silence / quiet / voice-like / loud / sudden loud (a rough band-energy rule, not speech recognition).</div><p><button id="bMic" onclick="toggleMic()">Start microphone</button> <span class="d" id="micInfo"></span></p></div>
<div class="card"><div class="k">Objects (optional)</div><div class="d" style="margin-top:8px">Names what the camera sees (person, cup, phone&hellip;) and reports when one appears, moves to another side, or leaves. Runs a small model inside this page on your webcam; no image leaves the browser. Turning it on downloads the model (about 6 MB) once from public CDNs (jsDelivr, Google storage). Needs the webcam on.</div><p><button id="bObj" onclick="toggleObjects()">Turn on object detection</button> <span class="d" id="objInfo"></span></p></div>
<div class="card"><div class="k">Text &rarr; text</div><input id="txt" placeholder="Type something and press Enter" style="width:100%;margin:8px 0" onkeydown="if(event.key==='Enter')sendText()"><div class="d">The core gets 32 hashed numbers; the language model (below) reads the actual words from the log.</div><p><button onclick="sendText()">Send text</button> <span class="d" id="txtInfo"></span></p></div></div>
<h2>Its own thoughts</h2><p class="sub">The core adds up surprise like a neuron adding up input. When the total crosses the line it wakes the language model, which writes one short thought about what just happened and remembers it. While the scene is calm nothing fires and the model is not called. Thoughts are text only: they cannot change anything.</p>
<div class="card"><div class="k" id="thInfo">&hellip;</div><div class="row"><span class="n">Tension</span><div class="bar"><i id="pot" style="left:0;width:0;background:var(--warn)"></i></div><span class="num" id="potNum"></span></div>
<label style="font-size:13.5px"><input type="checkbox" id="auto" checked onchange="setThinking(this.checked)" style="width:auto"> Let it think on its own (calls the language model at most once per 20 s)</label>
<div class="k" style="margin-top:12px">Over longer timescales</div><div id="ctxLines" class="d" style="margin:4px 0">&hellip;</div>
<div class="k" style="margin-top:12px">Expecting <span style="opacity:.7">(predictions the model made; it is only woken again if one fails, so a correct prediction costs nothing)</span></div><div id="expecting" class="d" style="margin:4px 0">Nothing.</div>
<div class="k" style="margin-top:12px">Watching for <span style="opacity:.7">(the model can ask for these; they only make matching events win attention, and its requests expire after 5 min)</span></div><div id="watches" class="d" style="margin:4px 0"></div>
<div style="display:flex;gap:8px;margin:6px 0"><input id="wph" style="flex:1" placeholder="e.g. person left" onkeydown="if(event.key==='Enter')addWatch()"><button onclick="addWatch()">Watch</button></div><span class="d" id="wErr"></span>
<div style="display:flex;gap:8px;margin:6px 0"><input id="tph" style="flex:1" placeholder="Teach it: what is happening right now? (e.g. making coffee)" onkeydown="if(event.key==='Enter')teachIt()"><button onclick="teachIt()" title="System 1 will recognise this situation next time without asking the model">Teach</button></div><span class="d" id="tErr"></span>
<div id="thoughts" style="margin-top:10px"><div class="empty">No thoughts yet. Move in front of the camera.</div></div></div>
<h2>Ask about what it saw</h2><p class="sub">The language model is not run per signal. It reads only the compressed sensor log below (plus older lines NSA retrieves for your question) when you ask.</p>
<div class="card"><div class="k" id="asstInfo">Language model: checking&hellip;</div>
<div style="display:flex;gap:8px;margin:8px 0"><input id="q" style="flex:1" placeholder="e.g. What moved in the last minute? Did I say anything?" onkeydown="if(event.key==='Enter')ask()"><button class="go" id="bAsk" onclick="ask()">Ask</button></div>
<div id="answer" style="font-size:15px;white-space:pre-wrap"></div>
<details id="ctx" style="display:none"><summary>What the model was given</summary><pre id="ctxText"></pre></details>
<div class="k" style="margin-top:12px">Sensor log (what the model reads, newest last)</div><pre id="slog" style="margin:4px 0 0">Nothing yet. Turn on a sensor.</pre></div>
<h2>What is happening</h2><p class="sub">Counts since the server started.</p><div class="grid" id="cards"></div>
<h2>What the core is reacting to</h2><p class="sub">Every signal is processed locally; signals compete for <b>attention</b> within each batch (up to 8 win), and winners change the internal state. When only a few signals arrive at once, all of them win; the competition shows when several sensors send together. The feed explains each one in words. This is the core's signal-level reasoning, not a language model's thoughts.</p>
<div class="card"><div class="k">Right now</div><div id="focus" class="d" style="font-size:14px;color:var(--txt);margin-top:4px">No activity yet.</div></div>
<div id="feed" style="margin-top:10px"></div>
<h2>Internal state</h2><p class="sub">Each bar is one of the 32 numbers of that layer: right of the centre is positive, left is negative. All zero means nothing has been processed yet.</p>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))"><div class="card"><div class="k">Uncertainty</div><div class="v" id="unc">&ndash;</div><div class="d">100% = the system knows nothing yet; it falls as signals are processed.</div></div>
<div class="card"><div class="k">Updates applied to the state</div><div class="v" id="upd">&ndash;</div><div class="d" id="elapsed"></div></div></div>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))" id="vecs"></div>
<h2>Active sensory regions</h2><p class="sub">Sources that recently sent signals the core is tracking.</p><div id="regions"></div>
<details><summary>Raw data and API token</summary><p>API token (only needed if the server was started with one): <input id="token" type="password"> <button onclick="saveToken()">Save</button></p><pre id="raw"></pre></details>
<script>
const $=id=>document.getElementById(id);const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));let seq=0;$('token').value=localStorage.getItem('nsaToken')||'';
function saveToken(){localStorage.setItem('nsaToken',$('token').value);refresh()}
function hdr(){const t=localStorage.getItem('nsaToken');const h={'Content-Type':'application/json'};if(t)h.Authorization='Bearer '+t;return h}
async function api(path,opt){const r=await fetch(path,Object.assign({headers:hdr()},opt||{}));if(!r.ok){let d='';try{d=(await r.json()).detail}catch(e){}throw Error(r.status+' '+(d||r.statusText))}return r.json()}
async function control(a){try{await api('/runtime/'+a,{method:'POST'});$('note').textContent=''}catch(e){$('note').className='err';$('note').textContent='Could not '+a+': '+e.message}refresh()}
async function testSignals(){try{for(let i=0;i<20;i++){const v=Array.from({length:16},(_,j)=>Math.sin((seq+i)/3+j));await api('/signals',{method:'POST',body:JSON.stringify({source:'dashboard-test',modality:'vision',values:v,timestamp:Date.now()/1000,salience:0.9,sequence:seq++})})}$('note').className='empty';$('note').textContent='Sent 20 test signals from a fake "dashboard-test" camera.'}catch(e){$('note').className='err';$('note').textContent='Could not send signals: '+e.message}refresh()}
const CARDS=[['Signals received','published_events','Signals sent to the core by sensors or this page.'],['Signals processed','processed_events','Signals the core has finished looking at.'],['Signals judged important','selected_events','Processed signals that were salient enough to act on.'],['State updates made','proposals_applied','Changes actually written to the internal state.'],['Signals dropped','dropped_events','Signals discarded because the core was overloaded. Should stay 0.']];
function bars(name,arr){const rows=arr.map((x,i)=>{const w=Math.min(50,Math.abs(x)*50);const st=x>=0?'left:50%;width:'+w+'%;background:var(--acc)':'right:50%;width:'+w+'%;background:var(--warn)';return '<div class="row"><span class="n">#'+i+'</span><div class="bar"><i style="'+st+'"></i></div><span class="num">'+x.toFixed(2)+'</span></div>'}).join('');const nz=arr.filter(x=>Math.abs(x)>1e-9).length;return '<div class="card"><div class="k">'+name[0]+' <span style="opacity:.7">('+(nz?nz+' of '+arr.length+' active':'all zero')+')</span></div><div class="d">'+name[1]+'</div><details><summary>show values</summary>'+rows+'</details></div>'}
async function refresh(){try{const [m,r,s]=await Promise.all([api('/metrics'),api('/regions'),api('/state')]);
const L=m.lifecycle,run=L==='running';running=run;const info={ready:['var(--warn)','Ready, not started','Nothing is being processed. Press Start, then Send test signals.'],running:['var(--ok)','Running','Listening for signals and updating the state.'],stopped:['var(--bad)','Stopped','Stopping is permanent for this server process: to run again, restart it with  make serve-operating.']}[L]||['var(--dim)',L,''];
$('dot').style.background=info[0];$('life').textContent=info[1];$('why').textContent=m.last_error?('Error: '+m.last_error):info[2];
$('bStart').disabled=L!=='ready';$('bTest').disabled=!run;$('bStop').disabled=L==='stopped';
$('cards').innerHTML=CARDS.map(c=>'<div class="card"><div class="k">'+c[0]+'</div><div class="v">'+m[c[1]]+'</div><div class="d">'+c[2]+'</div></div>').join('');
$('unc').textContent=(s.uncertainty*100).toFixed(0)+'%';$('upd').textContent=s.update_count;$('elapsed').textContent='Server up for '+m.elapsed_seconds.toFixed(0)+' s.';
$('vecs').innerHTML=bars(['Working memory','What the core is currently holding in mind.'],s.working)+bars(['Self state','The core\\'s estimate of its own condition.'],s.self_state)+bars(['Goal','The direction it is currently pursuing.'],s.goal);
$('regions').innerHTML=r.length?'<table><tr><th>Source</th><th>Kind</th><th>Signal size</th><th>Updates</th><th>Last seen</th></tr>'+r.map(x=>'<tr><td>'+esc(x.source)+'</td><td>'+esc(x.modality)+'</td><td>'+x.dimension+' numbers</td><td>'+x.updates+'</td><td>'+Math.max(0,Date.now()/1000-x.last_timestamp).toFixed(0)+' s ago</td></tr>').join('')+'</table>':'<div class="empty">None yet. Start the runtime and send some signals.</div>';
$('raw').textContent=JSON.stringify({metrics:m,state:s,regions:r},null,2)}catch(e){$('life').textContent='Cannot reach the server';$('why').textContent=String(e.message||e)}}

// ---- live sensors: capture in the browser, send only small numeric vectors ----
let running=false;const SQ={vision:0,audio:0,text:0},busy={},sent={vision:0,audio:0,text:0},skipped={vision:0,audio:0,text:0};
async function ensureRunning(){if(running)return true;try{await api('/runtime/start',{method:'POST'});running=true;$('note').textContent='';return true}catch(e){$('note').className='err';$('note').textContent='Sensors need the runtime running, and it could not be started: '+e.message;return false}}
async function send(source,modality,values,salience,meta){if(!running){$('note').className='err';$('note').textContent='The runtime is not running, so nothing is being sent. Press Start (turning a sensor on does this for you).';return false}
 if(busy[source]){skipped[modality]++;return false}busy[source]=true;
 try{await api('/signals',{method:'POST',body:JSON.stringify({source,modality,values,timestamp:Date.now()/1000,salience:Math.max(0,Math.min(1,salience)),sequence:SQ[modality]++,metadata:meta||{}})});sent[modality]++;return true}
 catch(e){$('note').className='err';$('note').textContent='Sensor send failed: '+e.message;return false}finally{busy[source]=false}}
let camStream=null,camTimer=null,prevFrame=null;const cv=document.createElement('canvas');cv.width=16;cv.height=12;const cx=cv.getContext('2d',{willReadFrequently:true});
async function toggleCam(){if(camStream){clearInterval(camTimer);camStream.getTracks().forEach(t=>t.stop());camStream=null;prevFrame=null;prevG=null;bg=null;fgHist=[];$('vwrap').style.display='none';$('bCam').textContent='Start webcam';$('camInfo').textContent='';return}
 if(!await ensureRunning())return;try{camStream=await navigator.mediaDevices.getUserMedia({video:{width:320,height:240}})}catch(e){$('camInfo').textContent='Blocked: '+e.message;return}
 const v=$('vid');v.srcObject=camStream;$('vwrap').style.display='block';await v.play();$('bCam').textContent='Stop webcam';
 camTimer=setInterval(()=>{cx.drawImage(v,0,0,16,12);const d=cx.getImageData(0,0,16,12).data,g=[];for(let i=0;i<d.length;i+=4)g.push((0.299*d[i]+0.587*d[i+1]+0.114*d[i+2])/255);
  const ev=analyseFrame(v);prevFrame=g;drawOverlay(ev);
  send('webcam','vision',g.map(x=>x*2-1),0.15+ev.motion*8,eventMeta(ev)).then(()=>{$('camInfo').textContent='sent '+sent.vision+' - '+ev.label+(ev.detail?' ('+ev.detail+')':'')+(skipped.vision?', skipped '+skipped.vision:'')});
  if(++dbgN%10===0)dbg('perception',{label:ev.label,detail:ev.detail,motion:+ev.motion.toFixed(4),fg:ev.fg,v:ev.v})},200)}
let dbgN=0;
function dbg(kind,data){try{fetch('/debug/client',{method:'POST',headers:hdr(),body:JSON.stringify({kind,data})}).catch(()=>{})}catch(e){}}
window.addEventListener('error',e=>dbg('js_error',{msg:String(e.message),line:e.lineno,src:String(e.filename||'').slice(-40)}));
window.addEventListener('unhandledrejection',e=>dbg('js_error',{msg:'unhandled rejection: '+String(e.reason&&e.reason.message||e.reason)}));
async function saveSnapshot(){const v=$('vid');if(!camStream){$('camInfo').textContent='Start the webcam first.';return}const c=document.createElement('canvas');c.width=320;c.height=240;c.getContext('2d').drawImage(v,0,0,320,240);
 try{const r=await api('/debug/snapshot',{method:'POST',body:JSON.stringify({data:c.toDataURL('image/jpeg',0.7)})});$('camInfo').textContent='Saved '+r.path}catch(e){$('camInfo').textContent='Snapshot failed: '+e.message}}
function drawOverlay(r){const c=$('ovl');if(!c)return;const g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);
 if(r.cells){const cw=c.width/GX,ch=c.height/GY;r.cells.forEach((m,i)=>{if(m>0.03){g.fillStyle='rgba(255,170,0,'+Math.min(0.55,m*2)+')';g.fillRect((i%GX)*cw,Math.floor(i/GX)*ch,cw,ch)}})}
 if(r.box){g.strokeStyle='#5fd38d';g.lineWidth=2;g.strokeRect(r.box[0]*c.width,r.box[1]*c.height,(r.box[2]-r.box[0])*c.width,(r.box[3]-r.box[1])*c.height)}
 g.fillStyle='#fff';g.shadowColor='#000';g.shadowBlur=3;g.font='12px sans-serif';g.fillText(r.label+(r.detail?' - '+r.detail:''),6,c.height-8)}
// Perception: 80x60 gray frames. Frame difference says WHERE things change (centroid of the change, share of cells), a slowly learned background says WHAT is in front of it
// (foreground box + centroid, tracked frame to frame for direction and for waving = horizontal velocity flipping sign). No model, no image leaves the page.
const AW=80,AH=60,GX=8,GY=6;const cv2=document.createElement('canvas');cv2.width=AW;cv2.height=AH;const cx2=cv2.getContext('2d',{willReadFrequently:true});
const RN=['upper-left','upper-middle','upper-right','middle-left','centre','middle-right','lower-left','lower-middle','lower-right'];let prevG=null,prevMean=0,bg=null,fgHist=[],vel=[0,0];
// waving = the foreground object's horizontal step flipping direction again and again
function eventMeta(ev){return{label:ev.label,detail:ev.detail,amount:ev.motion,discrete:/^(lights|scene changed)/.test(ev.label)}}
function extent(h,k){const v=h.filter(e=>e).map(e=>e[k]);return v.length?Math.max(...v)-Math.min(...v):0}
function reversals(h,k=2){const v=h.filter(e=>e&&Math.abs(e[k])>0.02).map(e=>e[k]);let flips=0;for(let i=1;i<v.length;i++)if(Math.sign(v[i])!==Math.sign(v[i-1]))flips++;return flips}
function analyseFrame(v){cx2.drawImage(v,0,0,AW,AH);const d=cx2.getImageData(0,0,AW,AH).data,N=AW*AH,g=new Float32Array(N);let mean=0;for(let i=0;i<N;i++){g[i]=(0.299*d[i*4]+0.587*d[i*4+1]+0.114*d[i*4+2])/255;mean+=g[i]}mean/=N;
 const r={label:'still scene',detail:'',motion:0,cells:null,box:null,fg:null,v:[0,0]};
 if(!prevG){prevG=g;bg=Float32Array.from(g);prevMean=mean;return r}
 const cells=new Array(GX*GY).fill(0),db=mean-prevMean;let tot=0,sx=0,sy=0,n=0,fx=0,fy=0,x0=AW,x1=0,y0=AH,y1=0,up=0,dn=0;
 if(Math.abs(db)>0.1)bg=Float32Array.from(g);
 for(let y=0;y<AH;y++)for(let x=0;x<AW;x++){const i=y*AW+x,sd=g[i]-prevG[i],df=Math.abs(sd);if(sd>0.04)up++;else if(sd<-0.04)dn++;tot+=df;sx+=x*df;sy+=y*df;cells[Math.floor(y/10)*GX+Math.floor(x/10)]+=df;
  const isfg=Math.abs(g[i]-bg[i])>0.1;if(isfg){n++;fx+=x;fy+=y;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y}bg[i]+=(isfg?0.003:0.05)*(g[i]-bg[i])}
 r.motion=tot/N;r.cells=cells.map(c=>c/100);
 if(n>=0.01*N){const cxn=fx/n/AW,cyn=fy/n/AH,last=fgHist[fgHist.length-1],dx=last?cxn-last[0]:0,dy=last?cyn-last[1]:0;vel=last?[0.5*vel[0]+0.5*dx,0.5*vel[1]+0.5*dy]:[0,0];
  r.fg={cx:+cxn.toFixed(2),cy:+cyn.toFixed(2),frac:+(n/N).toFixed(3)};r.box=[x0/AW,y0/AH,(x1+1)/AW,(y1+1)/AH];fgHist.push([cxn,cyn,dx,dy])}else{fgHist.push(null);vel=[0,0]}
 if(fgHist.length>14)fgHist.shift();
 // slow walkers move less than a pixel per frame: average the foreground's displacement over the last 5 frames as well
 const f0=fgHist[fgHist.length-6],f1=fgHist[fgHist.length-1];if(f0&&f1){const lv=[(f1[0]-f0[0])/5,(f1[1]-f0[1])/5];if(Math.hypot(lv[0],lv[1])>Math.hypot(vel[0],vel[1]))vel=lv}
 r.v=[+vel[0].toFixed(3),+vel[1].toFixed(3)];
 const active=cells.filter(c=>c/100>0.05).length,dcx=tot>0?sx/tot/AW:0.5,dcy=tot>0?sy/tot/AH:0.5,name=RN[Math.min(2,Math.floor(dcy*3))*3+Math.min(2,Math.floor(dcx*3))],
  sp=Math.hypot(vel[0],vel[1]),dirw=sp>0.006?(Math.abs(vel[0])>=Math.abs(vel[1])?(vel[0]>0?'moving right':'moving left'):(vel[1]>0?'moving down':'moving up')):'',
  where='x '+dcx.toFixed(2)+', y '+dcy.toFixed(2)+' - '+Math.round(active/(GX*GY)*100)+'% of frame';
 if(Math.abs(db)>0.1&&Math.max(up,dn)>=0.5*N){r.label=db>0?'lights got brighter':'lights got darker';r.detail=(Math.abs(db)*100).toFixed(0)+'% change'}
 else if(r.motion>0.2){r.label='scene changed completely';r.detail=(r.motion*100).toFixed(0)+'% of pixels'}
 else if(r.motion>0.01&&reversals(fgHist)>=3&&reversals(fgHist,3)>=3&&Math.min(extent(fgHist,0),extent(fgHist,1))>0.12){r.label='repeated irregular movement';r.detail='back and forth in both directions, '+where}
 else if(r.motion>0.01&&reversals(fgHist,3)>=3&&extent(fgHist,1)>=1.5*extent(fgHist,0)){r.label='repeated up-and-down movement';r.detail='bouncing, '+where}
 else if(r.motion>0.01&&reversals(fgHist)>=3){r.label='repeated side-to-side movement';r.detail='like waving, '+where}
 else if(active>=0.6*GX*GY){r.label='movement across the whole frame';r.detail=(r.motion*100).toFixed(0)+'% change'}
 else if(active>=1||(r.fg&&sp>0.008)){const fgn=r.fg?RN[Math.min(2,Math.floor(r.fg.cy*3))*3+Math.min(2,Math.floor(r.fg.cx*3))]:name;r.label='movement in the '+(active>=1?name:fgn);r.detail=(active>=1?where:'x '+r.fg.cx.toFixed(2)+', y '+r.fg.cy.toFixed(2)+' - slow')+(dirw?' - '+dirw:'')}
 prevG=g;prevMean=mean;return r}
let micStream=null,micTimer=null,actx=null;
async function toggleMic(){if(micStream){clearInterval(micTimer);micStream.getTracks().forEach(t=>t.stop());actx.close();micStream=null;$('lvl').style.width='0';$('bMic').textContent='Start microphone';$('micInfo').textContent='';return}
 if(!await ensureRunning())return;try{micStream=await navigator.mediaDevices.getUserMedia({audio:true})}catch(e){$('micInfo').textContent='Blocked: '+e.message;return}
 actx=new AudioContext();const an=actx.createAnalyser();an.fftSize=1024;actx.createMediaStreamSource(micStream).connect(an);const buf=new Uint8Array(an.frequencyBinCount);$('bMic').textContent='Stop microphone';
 micTimer=setInterval(()=>{an.getByteFrequencyData(buf);const bands=[],per=Math.floor(buf.length/32);for(let b=0;b<32;b++){let t=0;for(let i=0;i<per;i++)t+=buf[b*per+i];bands.push(t/per/255)}
  const level=bands.reduce((a,b)=>a+b,0)/32;$('lvl').style.width=Math.min(100,level*250)+'%';
  const ev=analyseAudio(bands,level);send('microphone','audio',bands,level*4,{label:ev.label,detail:ev.detail,amount:level}).then(()=>{$('micInfo').textContent='sent '+sent.audio+(skipped.audio?', skipped '+skipped.audio:'')})},100)}
// ---- objects: pure event logic (tested in node) + lazy-loaded coco-ssd ----
function posName(b,w,h){const cx=(b[0]+b[2]/2)/w,cy=(b[1]+b[3]/2)/h;return{col:cx<.33?'left':cx>.66?'right':'centre',row:cy<.33?'upper':cy>.66?'lower':'middle',cx,cy}}
function objectEvents(preds,st,w,h){const ev=[],best={},count={};
 for(const p of preds){if(p.score<0.6)continue;count[p.class]=(count[p.class]||0)+1;if(!best[p.class]||p.score>best[p.class].score)best[p.class]=p}
 for(const c of Object.keys(best)){const s=st[c]=st[c]||{seen:0,miss:0,present:false,col:'',n:0},b=best[c],pn=posName(b.bbox,w,h);s.seen++;s.miss=0;
  const base={cls:c,cx:pn.cx,cy:pn.cy,size:b.bbox[2]*b.bbox[3]/(w*h),score:b.score};
  if(!s.present&&s.seen>=2){s.present=true;s.col=pn.col;s.n=count[c];ev.push(Object.assign({label:c+' appeared',detail:'on the '+pn.col+(count[c]>1?', '+count[c]+' in view':'')},base))}
  else if(s.present&&count[c]>s.n){ev.push(Object.assign({label:c+' appeared',detail:'now '+count[c]+' in view'},base));s.n=count[c]}
  else if(s.present&&count[c]<s.n){ev.push(Object.assign({label:c+' left',detail:count[c]+' still in view'},base));s.n=count[c]}
  else if(s.present&&pn.col!==s.col){ev.push(Object.assign({label:c+' moved to the '+pn.col,detail:'from the '+s.col},base));s.col=pn.col}}
 for(const c of Object.keys(st)){if(best[c])continue;const s=st[c];s.seen=0;s.miss++;if(s.present&&s.miss>=3){s.present=false;s.n=0;ev.push({label:c+' left',detail:'last seen on the '+s.col,cls:c,cx:0,cy:0,size:0,score:0})}}
 return ev}
let objModel=null,objTimer=null,objBusy=false;const objState={};
function loadScript(src){return new Promise((ok,bad)=>{const t=document.createElement('script');t.src=src;t.onload=ok;t.onerror=()=>bad(Error('could not load '+src));document.head.appendChild(t)})}
async function toggleObjects(){if(objTimer){clearInterval(objTimer);objTimer=null;$('bObj').textContent='Turn on object detection';$('objInfo').textContent='';return}
 if(!camStream){$('objInfo').textContent='Start the webcam first.';return}
 try{if(!objModel){$('objInfo').textContent='Downloading model...';await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js');objModel=await cocoSsd.load({base:'lite_mobilenet_v2'})}}
 catch(e){$('objInfo').textContent='Could not load the model: '+e.message;return}
 $('bObj').textContent='Turn off object detection';$('objInfo').textContent='running';const v=$('vid');
 objTimer=setInterval(async()=>{if(objBusy||!camStream)return;objBusy=true;try{const preds=await objModel.detect(v);const evs=objectEvents(preds,objState,v.videoWidth,v.videoHeight);
  $('objInfo').textContent=preds.filter(p=>p.score>=0.6).map(p=>p.class).join(', ')||'nothing recognised';
  for(const e of evs){const h=hash(e.cls);await send('webcam-objects','vision',[((h&255)/127.5)-1,(((h>>8)&255)/127.5)-1,(((h>>16)&255)/127.5)-1,(((h>>24)&255)/127.5)-1,e.cx,e.cy,e.size,e.score],0.85,{label:e.label,detail:e.detail,discrete:true})}}finally{objBusy=false}},700)}
let avgLevel=0;
function analyseAudio(bands,level){const sum=bands.reduce((a,b)=>a+b,0),low=bands.slice(0,6).reduce((a,b)=>a+b,0)/(sum||1);let label,detail=(level*100).toFixed(0)+'% loudness';
 if(level-avgLevel>0.15)label='a sudden loud sound';else if(level<0.02){label='silence';detail=''}else if(level>0.25)label='loud sound';else if(low>0.6&&level>0.05)label='voice-like sound';else label='quiet background sound';
 avgLevel=0.7*avgLevel+0.3*level;return{label,detail}}
function hash(w){let h=2166136261;for(const c of w){h^=c.charCodeAt(0);h=Math.imul(h,16777619)}return h>>>0}
async function sendText(){const t=$('txt').value.trim();if(!t)return;if(!await ensureRunning())return;const v=new Array(32).fill(0);for(const w of t.toLowerCase().match(/[\\p{L}\\p{N}']+/gu)||[]){const h=hash(w);v[h%32]+=(h&0x80000000)?-1:1}
 const n=Math.hypot(...v)||1;const ok=await send('keyboard','text',v.map(x=>x/n),0.8,{label:'typed text',detail:t.slice(0,100),discrete:true});$('txtInfo').textContent=ok?'sent':'not sent (is the runtime running?)';if(ok)$('txt').value=''}

// ---- activity feed: what the core made of each signal ----
let lastId=0,feedRows=[];
async function pollActivity(){try{const a=await api('/activity?since='+lastId+'&limit=60');if(!a.length)return;lastId=a[a.length-1].id;feedRows=feedRows.concat(a).slice(-40);
 const sel=feedRows.filter(e=>e.selected),recent=feedRows.slice(-20);const by={};recent.forEach(e=>{(by[e.source]=by[e.source]||{n:0,s:0,pe:0});by[e.source].n++;by[e.source].s+=e.selected?1:0;by[e.source].pe+=e.prediction_error});
 $('focus').innerHTML=Object.entries(by).map(([k,v])=>'<b>'+esc(k)+'</b>: attended to '+v.s+' of its last '+v.n+' signals, average surprise '+(v.pe/v.n).toFixed(2)).join('<br>')+(sel.length?'<br><br>Latest: '+esc(sel[sel.length-1].text):'');
 const mini=(n,x)=>'<span class="mini">'+n+'<span class="bar"><i style="left:0;width:'+Math.min(100,x*100)+'%;background:var(--acc)"></i></span></span>';
 $('feed').innerHTML=feedRows.slice().reverse().slice(0,25).map(e=>'<div class="feed-row '+(e.selected?'sel':'ign')+'"><span class="tag">'+(e.selected?'attended':'ignored')+'</span><span>'+esc(e.text)+'</span><span>'+mini('surprise',e.prediction_error)+mini('novelty',e.novelty)+'</span></div>').join('')}catch(e){}}
// ---- language layer ----
async function pollAssistant(){try{const a=await api('/assistant');$('asstInfo').textContent=a.enabled?'Language model: '+a.model+' ('+a.episodes+' events logged, '+a.questions_answered+' questions answered)':'Language model: not attached (start the server without --no-assistant)';$('bAsk').disabled=!a.enabled;if(a.enabled){$('pot').style.width=Math.min(100,a.potential/a.threshold*100)+'%';$('potNum').textContent=Math.round(a.potential/a.threshold*100)+'%';$('thInfo').textContent=a.thinking?'Thinking now...':(a.thinking_error?'Last attempt failed: '+a.thinking_error:a.thoughts+' thoughts so far');$('auto').checked=a.autonomous}
 if(a.enabled){const hb=a.habituation;$('ctxLines').innerHTML=(a.context.length?a.context.map(esc).join('<br>'):'Nothing yet.')+'<br><span style="opacity:.8">Habituation: '+hb.percepts+' situations learned; '+hb.model_calls+' model calls, '+hb.familiar+' thoughts recognised instead of re-asking.'+(a.system1?' System 1 (no model): '+a.system1.decisions+' instant answers, '+a.system1.abstentions+' passed to the model, '+a.system1.learned.length+' learned.':'')+'</span>';
 $('expecting').innerHTML=a.expectations.length?a.expectations.map(x=>'<div><b style="color:var(--'+(x.status==='violated'?'bad':x.status==='met'?'ok':'warn')+')">'+x.status+'</b> '+(x.negative?'no ':'')+esc(x.phrase)+(x.status==='pending'?' (by '+new Date(x.deadline*1000).toLocaleTimeString()+')':'')+'</div>').join(''):'Nothing.'}
 if(a.enabled){$('watches').innerHTML=a.watches.length?a.watches.map(w=>'<span class="tag" style="margin-right:8px">'+esc(w.phrase)+' ('+w.by+', '+w.hits+' hits) <a href="#" onclick="delWatch('+w.id+');return false" style="color:var(--bad)">remove</a></span>').join(''):'Nothing.'}
 if(a.log.length)$('slog').textContent=a.log.join('\\n')}catch(e){}}
let lastThought=0,thoughtRows=[];
async function pollThoughts(){try{const t=await api('/thoughts?since='+lastThought);if(!t.length)return;lastThought=t[t.length-1].id;thoughtRows=thoughtRows.concat(t).slice(-15);
 $('thoughts').innerHTML=thoughtRows.slice().reverse().map(x=>'<div class="feed-row sel" style="grid-template-columns:70px 1fr"><span class="tag">'+new Date(x.t*1000).toLocaleTimeString()+'</span><span>'+esc(x.text)+'<div class="d">triggered by: '+esc(x.reason)+' &middot; '+(x.system===1?'System 1 ('+esc(x["class"])+', '+x.latency+' s after trigger, no model)':x.seconds+' s')+(x.familiar?' &middot; recognised from situation #'+x.percept+' seen '+x.seen+' times (no model call)':'')+(x.expect?' &middot; predicted "'+esc(x.expect.phrase||x.expect.text)+'": '+(x.expect.accepted?'accepted':'refused ('+esc(x.expect.reason)+')'):'')+(x.watch?' &middot; asked to watch "'+esc(x.watch.phrase)+'": '+(x.watch.accepted?'accepted':'refused ('+esc(x.watch.reason)+')'):'')+'</div></span></div>').join('')}catch(e){}}
async function addWatch(){const p=$('wph').value.trim();if(!p)return;try{await api('/watches',{method:'POST',body:JSON.stringify({phrase:p})});$('wph').value='';$('wErr').textContent=''}catch(e){$('wErr').textContent=e.message}pollAssistant()}
async function teachIt(){const p=$('tph').value.trim();if(!p)return;try{const r=await api('/teach',{method:'POST',body:JSON.stringify({phrase:p})});$('tph').value='';$('tErr').textContent='learned: '+r.text}catch(e){$('tErr').textContent=e.message}pollAssistant()}
async function delWatch(id){try{await api('/watches/'+id,{method:'DELETE'})}catch(e){}pollAssistant()}
async function setThinking(on){try{await api('/assistant/thinking',{method:'POST',body:JSON.stringify({enabled:on})})}catch(e){}}
async function ask(){const q=$('q').value.trim();if(!q)return;$('bAsk').disabled=true;$('answer').className='';$('answer').textContent='Thinking... (the first question loads the model and can take a minute)';
 try{const r=await api('/ask',{method:'POST',body:JSON.stringify({question:q})});$('answer').textContent=r.answer+'\\n\\n('+r.model+', '+r.seconds+' s)';$('ctxText').textContent='Recent log:\\n'+(r.recent_log.join('\\n')||'(none)')+(r.retrieved.length?'\\n\\nOlder lines NSA retrieved:\\n'+r.retrieved.join('\\n'):'');$('ctx').style.display='block'}
 catch(e){$('answer').className='err';$('answer').textContent=e.message}finally{$('bAsk').disabled=false}}
let pageVer=null;async function pollVersion(){try{const r=await fetch('/version');const j=await r.json();if(pageVer===null)pageVer=j.page;else if(j.page!==pageVer)location.reload()}catch(e){}}
setInterval(pollVersion,2000);pollVersion();
refresh();pollAssistant();setInterval(refresh,1000);setInterval(pollActivity,700);setInterval(pollAssistant,1000);setInterval(pollThoughts,1500);
</script></body></html>"""


def build_app(dimension: int, model: str | None, debug_log: bool, token: str | None = None) -> FastAPI:
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState
    from nsa.server.debuglog import DebugLog

    assistant = None
    if model:
        from nsa.server.assistant import build_ollama_assistant
        assistant = build_ollama_assistant(model)
    return create_app(NSAOperatingRuntime(PersistentCognitiveState(dimension)), api_token=token, assistant=assistant, debug=DebugLog() if debug_log else None)


def dev_app() -> FastAPI:
    """Factory used by ``--dev`` (uvicorn reloads it when the code changes)."""
    import os
    return build_app(int(os.environ.get("NSA_DEV_DIMENSION", "32")), os.environ.get("NSA_DEV_MODEL") or None, os.environ.get("NSA_DEV_DEBUG", "1") == "1")


def main() -> None:
    """Run the standalone local harness: python -m nsa.server.operating_api."""
    import argparse
    import os
    import uvicorn
    from nsa.runtime.cce_persistent_state import PersistentCognitiveState

    parser = argparse.ArgumentParser(description="Run the NSA local operating harness")
    parser.add_argument("--dimension", type=int, default=32, help="CCE soft-state dimension")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--model", default=os.environ.get("NSA_ASSISTANT_MODEL", "qwen2.5:3b"), help="local Ollama model that answers questions about the sensor log")
    parser.add_argument("--no-debug-log", action="store_true", help="do not write logs/operating/session-*.jsonl")
    parser.add_argument("--dev", action="store_true", help="restart on code changes and reload the page (for development)")
    parser.add_argument("--no-assistant", action="store_true", help="run the sensory core only, without the language layer")
    args = parser.parse_args()
    token = os.environ.get("NSA_API_TOKEN")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not token:
        parser.error("NSA_API_TOKEN is required when binding beyond loopback")
    if args.dev:
        os.environ.update({"NSA_DEV_DIMENSION": str(args.dimension), "NSA_DEV_MODEL": "" if args.no_assistant else args.model, "NSA_DEV_DEBUG": "0" if args.no_debug_log else "1"})
        uvicorn.run("nsa.server.operating_api:dev_app", factory=True, host=args.host, port=args.port, reload=True, reload_dirs=[str(Path(__file__).resolve().parents[1])])
        return
    uvicorn.run(build_app(args.dimension, None if args.no_assistant else args.model, not args.no_debug_log, token), host=args.host, port=args.port)


if __name__ == "__main__":
    main()


__all__ = ["SignalInput", "create_app", "main"]
