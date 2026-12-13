from pathlib import Path
import json, uuid
from .config import ARTIFACT_ROOT

def create_app():
    try: from fastapi import FastAPI, HTTPException
    except ImportError: raise RuntimeError("FastAPI is required for the dashboard; install requirements.txt")
    app = FastAPI(title="Underwater Lobster Tracker", version="0.1.0")
    @app.get("/health")
    def health(): return {"status":"ok"}
    @app.get("/runs")
    def runs():
        root = ARTIFACT_ROOT / "runs"; return [{"run_id":p.name, "artifacts":sorted(x.name for x in p.iterdir())} for p in sorted(root.glob("*")) if p.is_dir()] if root.exists() else []
    @app.get("/runs/{run_id}")
    def run(run_id: str):
        p=ARTIFACT_ROOT/"runs"/run_id
        if not p.exists(): raise HTTPException(404, "run not found")
        return {"run_id":run_id, "files":sorted(x.name for x in p.iterdir())}
    @app.get("/", response_class=None)
    def index():
        from fastapi.responses import HTMLResponse
        return HTMLResponse('<html><body><h1>Underwater Lobster Tracker</h1><p>Use <a href="/docs">/docs</a> for the local API.</p><h2>Runs</h2><pre id="runs">loading...</pre><script>fetch("/runs").then(r=>r.json()).then(x=>runs.textContent=JSON.stringify(x,null,2))</script></body></html>')
    return app
