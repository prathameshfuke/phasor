"""API and web UI on one port:  python -m backend.main"""
from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from backend.dsp.loader import CaptureError
from backend.ml.inference import MODEL_PATH
from backend.pipeline import analyze
from backend.reports.exporter import to_html, to_json, to_markdown

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demo_captures"
MAX_UPLOAD = 256 * 1024 * 1024
KEEP = 50  # ponytail: reports live in memory and the oldest go first; use a database if they must survive a restart

app = FastAPI(title="RF signal analysis workbench")
app.add_middleware(GZipMiddleware, minimum_size=2048)
_results: OrderedDict[str, dict] = OrderedDict()
_lock = Lock()


def _run(data: bytes, filename: str, sample_rate: float | None, dtype: str | None) -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(503, "No trained model. Run: python -m backend.ml.train")
    try:
        result = analyze(data, filename, sample_rate, dtype)
    except CaptureError as e:
        raise HTTPException(422, str(e)) from e
    with _lock:
        _results[result["analysis_id"]] = result
        while len(_results) > KEEP:
            _results.popitem(last=False)
    return result


def _demos() -> list[dict]:
    index = DEMOS / "index.json"
    return json.loads(index.read_text()) if index.exists() else []


# Plain `def`: FastAPI runs these in a worker thread, so the heavy maths does not block other requests.
@app.post("/api/analyze")
def analyze_upload(file: Annotated[UploadFile, File()], sample_rate: Annotated[float | None, Form()] = None,
                   dtype: Annotated[str | None, Form()] = None) -> dict:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD >> 20} MB")
    return _run(data, Path(file.filename or "capture").name, sample_rate, dtype or None)


@app.get("/api/samples")
def samples() -> list[dict]:
    return [{k: d[k] for k in ("filename", "title", "note", "sample_rate_hz")} for d in _demos()]


@app.post("/api/samples/{filename}/analyze")
def analyze_sample(filename: str) -> dict:
    demo = next((d for d in _demos() if d["filename"] == filename), None)  # the index is the allowlist
    if demo is None:
        raise HTTPException(404, "No such demo capture")
    return _run((DEMOS / filename).read_bytes(), filename, demo["sample_rate_hz"], None)


@app.get("/api/report/{analysis_id}")
def report(analysis_id: str, format: Literal["html", "md", "json"] = "html") -> Response:
    with _lock:
        result = _results.get(analysis_id)
    if result is None:
        raise HTTPException(404, "Report not found. Reports are kept until the server restarts; analyse the capture again")
    render, media = {"html": (to_html, "text/html"), "md": (to_markdown, "text/markdown"),
                     "json": (to_json, "application/json")}[format]
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(result["filename"]).stem)[:80] or "capture"
    return Response(render(result), media_type=f"{media}; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{stem}_report.{format}"'})


@app.get("/api/model")
def model_metrics() -> dict:
    path = MODEL_PATH.parent / "metrics.json"
    if not path.exists():
        raise HTTPException(404, "No metrics yet")
    return json.loads(path.read_text())


if (ROOT / "frontend" / "dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "frontend" / "dist", html=True))

if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
