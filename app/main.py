"""FastAPI service for the CSV auto-analyzer. Run from the project root:  uvicorn app.main:app --reload"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .analyzer import MAX_BYTES, MAX_COLS, MAX_ROWS, AnalyzeError, analyze_bytes

BASE = Path(__file__).resolve().parent.parent
SAMPLE = BASE / "data" / "sample_course_enrollments.csv"

app = FastAPI(title="CSV Auto-Analyzer API", version="1.0.0")
origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/limits")
def limits():
    return {"max_mb": MAX_BYTES // 1024 // 1024, "max_rows": MAX_ROWS, "max_cols": MAX_COLS}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)   # read at most one byte over the limit; the file is never saved
    try:
        return analyze_bytes(data, file.filename or "upload.csv")
    except AnalyzeError as e:
        raise HTTPException(400, str(e))


@app.get("/api/sample")
def sample():
    return analyze_bytes(SAMPLE.read_bytes(), "sample_course_enrollments.csv")


@app.get("/api/sample.csv")
def sample_csv():
    return FileResponse(SAMPLE, media_type="text/csv", filename="sample_course_enrollments.csv")


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
