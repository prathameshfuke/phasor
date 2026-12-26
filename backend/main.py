"""API and web UI on one port:  python -m backend.main"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from backend.dsp.loader import CaptureError
from backend.ml.inference import MODEL_PATH
from backend.pipeline import analyze
from backend.reports.exporter import to_html, to_markdown

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "demo_captures"
MAX_UPLOAD = 256 * 1024 * 1024

app = FastAPI(title="RF signal analysis workbench")
app.add_middleware(GZipMiddleware, minimum_size=2048)


def _run(data: bytes, filename: str, sample_rate: float | None, dtype: str | None, file_bytes: int = 0) -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(503, "No trained model. Run: python -m backend.ml.train")
    try:
        result = analyze(data, filename, sample_rate, dtype)
    except CaptureError as e:
        raise HTTPException(422, str(e)) from e
    if file_bytes > len(data) and not result["metadata"]["truncated"]:
        result["metadata"]["warnings"].append(
            f"Only the first {len(data) / 1e6:.1f} MB of this {file_bytes / 1e6:.1f} MB recording was sent and analysed")
    # The reports travel with the result, so the server keeps nothing and any copy of it can answer.
    return result | {"reports": {"html": to_html(result), "md": to_markdown(result)}}


def _demos() -> list[dict]:
    index = DEMOS / "index.json"
    return json.loads(index.read_text()) if index.exists() else []


# Plain `def`: FastAPI runs these in a worker thread, so the heavy maths does not block other requests.
@app.post("/api/analyze")
def analyze_upload(file: Annotated[UploadFile, File()], sample_rate: Annotated[float | None, Form()] = None,
                   dtype: Annotated[str | None, Form()] = None,
                   file_bytes: Annotated[int, Form()] = 0) -> dict:
    """`file_bytes` is the full size of a recording whose beginning alone was sent."""
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD >> 20} MB")
    return _run(data, Path(file.filename or "capture").name, sample_rate, dtype or None, file_bytes)


@app.get("/api/samples")
def samples() -> list[dict]:
    return [{k: d[k] for k in ("filename", "title", "note", "sample_rate_hz")} for d in _demos()]


@app.post("/api/samples/{filename}/analyze")
def analyze_sample(filename: str) -> dict:
    demo = next((d for d in _demos() if d["filename"] == filename), None)  # the index is the allowlist
    if demo is None:
        raise HTTPException(404, "No such demo capture")
    return _run((DEMOS / filename).read_bytes(), filename, demo["sample_rate_hz"], None)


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
