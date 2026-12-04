"""Local HTTP control plane and lightweight live dashboard for NSA.

Bind to loopback by default. If exposed beyond localhost, configure a strong
bearer token and place the service behind TLS and an authenticated network edge.
This API accepts numeric feature vectors; device capture adapters are separate.
"""
from __future__ import annotations

import hmac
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
    metadata: dict[str, Any] = Field(default_factory=dict)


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


def create_app(runtime: NSAOperatingRuntime, *, api_token: str | None = None) -> FastAPI:
    """Create an API around an existing runtime; does not start it automatically."""
    if api_token is not None and len(api_token) < 24:
        raise ValueError("api_token must contain at least 24 characters")

    app = FastAPI(title="NSA Local Control", version="0.1.0")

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
        try:
            typed = NeuralSignal(
                source=signal.source,
                modality=signal.modality,
                values=tuple(signal.values),
                timestamp=signal.timestamp,
                confidence=signal.confidence,
                salience=signal.salience,
                sequence=signal.sequence,
                metadata=signal.metadata,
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
</style></head><body>
<h1>Neural State Architecture</h1>
<p class="sub">A live view of the signal-processing core. It takes in numeric signals (vision, audio, text&hellip;), decides which ones matter, and updates an internal state. It does not run a language model.</p>
<div class="banner"><div class="dot" id="dot"></div><div><b id="life">Connecting&hellip;</b></div><div class="why" id="why"></div>
<button class="go" id="bStart" onclick="control('start')">Start</button><button id="bTest" onclick="testSignals()">Send 20 test signals</button><button id="bStop" onclick="control('stop')">Stop for good</button></div>
<div id="note" class="empty"></div>
<h2>What is happening</h2><p class="sub">Counts since the server started.</p><div class="grid" id="cards"></div>
<h2>Internal state</h2><p class="sub">Each bar is one of the 32 numbers of that layer: right of the centre is positive, left is negative. All zero means nothing has been processed yet.</p>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))"><div class="card"><div class="k">Uncertainty</div><div class="v" id="unc">&ndash;</div><div class="d">100% = the system knows nothing yet; it falls as signals are processed.</div></div>
<div class="card"><div class="k">Updates applied to the state</div><div class="v" id="upd">&ndash;</div><div class="d" id="elapsed"></div></div></div>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))" id="vecs"></div>
<h2>Active sensory regions</h2><p class="sub">Sources that recently sent signals the core is tracking.</p><div id="regions"></div>
<details><summary>Raw data and API token</summary><p>API token (only needed if the server was started with one): <input id="token" type="password"> <button onclick="saveToken()">Save</button></p><pre id="raw"></pre></details>
<script>
const $=id=>document.getElementById(id);let seq=0;$('token').value=localStorage.getItem('nsaToken')||'';
function saveToken(){localStorage.setItem('nsaToken',$('token').value);refresh()}
function hdr(){const t=localStorage.getItem('nsaToken');const h={'Content-Type':'application/json'};if(t)h.Authorization='Bearer '+t;return h}
async function api(path,opt){const r=await fetch(path,Object.assign({headers:hdr()},opt||{}));if(!r.ok){let d='';try{d=(await r.json()).detail}catch(e){}throw Error(r.status+' '+(d||r.statusText))}return r.json()}
async function control(a){try{await api('/runtime/'+a,{method:'POST'});$('note').textContent=''}catch(e){$('note').className='err';$('note').textContent='Could not '+a+': '+e.message}refresh()}
async function testSignals(){try{for(let i=0;i<20;i++){const v=Array.from({length:16},(_,j)=>Math.sin((seq+i)/3+j));await api('/signals',{method:'POST',body:JSON.stringify({source:'dashboard-test',modality:'vision',values:v,timestamp:Date.now()/1000,salience:0.9,sequence:seq++})})}$('note').className='empty';$('note').textContent='Sent 20 test signals from a fake "dashboard-test" camera.'}catch(e){$('note').className='err';$('note').textContent='Could not send signals: '+e.message}refresh()}
const CARDS=[['Signals received','published_events','Signals sent to the core by sensors or this page.'],['Signals processed','processed_events','Signals the core has finished looking at.'],['Signals judged important','selected_events','Processed signals that were salient enough to act on.'],['State updates made','proposals_applied','Changes actually written to the internal state.'],['Signals dropped','dropped_events','Signals discarded because the core was overloaded. Should stay 0.']];
function bars(name,arr){const rows=arr.map((x,i)=>{const w=Math.min(50,Math.abs(x)*50);const st=x>=0?'left:50%;width:'+w+'%;background:var(--acc)':'right:50%;width:'+w+'%;background:var(--warn)';return '<div class="row"><span class="n">#'+i+'</span><div class="bar"><i style="'+st+'"></i></div><span class="num">'+x.toFixed(2)+'</span></div>'}).join('');const nz=arr.filter(x=>Math.abs(x)>1e-9).length;return '<div class="card"><div class="k">'+name[0]+' <span style="opacity:.7">('+(nz?nz+' of '+arr.length+' active':'all zero')+')</span></div><div class="d">'+name[1]+'</div><details><summary>show values</summary>'+rows+'</details></div>'}
async function refresh(){try{const [m,r,s]=await Promise.all([api('/metrics'),api('/regions'),api('/state')]);
const L=m.lifecycle,run=L==='running';const info={ready:['var(--warn)','Ready, not started','Nothing is being processed. Press Start, then Send test signals.'],running:['var(--ok)','Running','Listening for signals and updating the state.'],stopped:['var(--bad)','Stopped','Stopping is permanent for this server process: to run again, restart it with  make serve-operating.']}[L]||['var(--dim)',L,''];
$('dot').style.background=info[0];$('life').textContent=info[1];$('why').textContent=m.last_error?('Error: '+m.last_error):info[2];
$('bStart').disabled=L!=='ready';$('bTest').disabled=!run;$('bStop').disabled=L==='stopped';
$('cards').innerHTML=CARDS.map(c=>'<div class="card"><div class="k">'+c[0]+'</div><div class="v">'+m[c[1]]+'</div><div class="d">'+c[2]+'</div></div>').join('');
$('unc').textContent=(s.uncertainty*100).toFixed(0)+'%';$('upd').textContent=s.update_count;$('elapsed').textContent='Server up for '+m.elapsed_seconds.toFixed(0)+' s.';
$('vecs').innerHTML=bars(['Working memory','What the core is currently holding in mind.'],s.working)+bars(['Self state','The core\\'s estimate of its own condition.'],s.self_state)+bars(['Goal','The direction it is currently pursuing.'],s.goal);
$('regions').innerHTML=r.length?'<table><tr><th>Source</th><th>Kind</th><th>Signal size</th><th>Updates</th><th>Last seen</th></tr>'+r.map(x=>'<tr><td>'+x.source+'</td><td>'+x.modality+'</td><td>'+x.dimension+' numbers</td><td>'+x.updates+'</td><td>'+Math.max(0,Date.now()/1000-x.last_timestamp).toFixed(0)+' s ago</td></tr>').join('')+'</table>':'<div class="empty">None yet. Start the runtime and send some signals.</div>';
$('raw').textContent=JSON.stringify({metrics:m,state:s,regions:r},null,2)}catch(e){$('life').textContent='Cannot reach the server';$('why').textContent=String(e.message||e)}}
refresh();setInterval(refresh,1000);
</script></body></html>"""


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
    args = parser.parse_args()
    token = os.environ.get("NSA_API_TOKEN")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not token:
        parser.error("NSA_API_TOKEN is required when binding beyond loopback")
    runtime = NSAOperatingRuntime(PersistentCognitiveState(args.dimension))
    uvicorn.run(create_app(runtime, api_token=token), host=args.host, port=args.port)


if __name__ == "__main__":
    main()


__all__ = ["SignalInput", "create_app", "main"]
