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
            raise HTTPException(status_code=409, detail="Runtime is stopped")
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
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>NSA · Local Control</title><style>
:root{color-scheme:dark;font:15px system-ui;background:#10151d;color:#e8eef6}
body{max-width:1100px;margin:36px auto;padding:0 20px}h1{font-size:28px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}
article{background:#1b2634;border:1px solid #344456;border-radius:12px;padding:18px}
.value{font-size:26px;font-weight:650;margin-top:8px}button{padding:10px 16px;margin:8px 8px 16px 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#b9c9dc}
small{color:#9eafc2}.error{color:#ff9b9b}
</style></head><body><h1>Neural State Architecture</h1>
<p><small>Continuous sensory substrate · local control plane</small></p>
<label>API token <input id="token" type="password" placeholder="Optional for localhost"></label>
<button onclick="saveToken()">Save token</button><button onclick="control('start')">Start runtime</button><button onclick="control('stop')">Stop runtime</button>
<div class="grid" id="cards"></div><h2>Active sensory regions</h2><pre id="regions">Loading…</pre>
<h2>Cognitive soft state</h2><pre id="state">Loading…</pre><p id="status"></p>
<script>
document.getElementById('token').value=localStorage.getItem('nsaToken')||'';
function saveToken(){localStorage.setItem('nsaToken',document.getElementById('token').value);refresh()}
function headers(){const t=localStorage.getItem('nsaToken');return t?{'Authorization':'Bearer '+t}:{}}
async function get(path){const r=await fetch(path,{headers:headers()});if(!r.ok)throw Error(r.status+' '+r.statusText);return r.json()}
async function control(action){try{const r=await fetch('/runtime/'+action,{method:'POST',headers:headers()});if(!r.ok)throw Error(r.status+' '+r.statusText);await refresh()}catch(e){showError(e)}}
function showError(e){document.getElementById('status').textContent=e;document.getElementById('status').className='error'}
async function refresh(){try{
const [m,r,s]=await Promise.all([get('/metrics'),get('/regions'),get('/state')]);
const items={Lifecycle:m.lifecycle,'Events processed':m.processed_events,'Batches':m.processed_batches,
'Dropped events':m.dropped_events,'Selected events':m.selected_events,'Proposals applied':m.proposals_applied,
'Elapsed seconds':m.elapsed_seconds.toFixed(1)};
document.getElementById('cards').innerHTML=Object.entries(items).map(([k,v])=>
'<article><small>'+k+'</small><div class="value">'+v+'</div></article>').join('');
document.getElementById('regions').textContent=JSON.stringify(r,null,2);
document.getElementById('state').textContent=JSON.stringify(s,null,2);
document.getElementById('status').textContent=m.last_error||'Connected · refreshing every second';
}catch(e){showError(e)}}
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
