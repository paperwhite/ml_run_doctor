from __future__ import annotations

import io
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .analysis import diagnose

app = FastAPI(title="ML Run Doctor API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze")
async def analyze(files: Annotated[list[UploadFile], File(...)]) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one CSV file.")

    results = []
    for uploaded in files:
        if not uploaded.filename or not uploaded.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail=f"{uploaded.filename or 'File'} is not a CSV.")
        raw = await uploaded.read()
        try:
            frame = pd.read_csv(io.BytesIO(raw))
            results.append(diagnose(frame, uploaded.filename))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not analyze {uploaded.filename}: {exc}") from exc

    ranking = sorted(
        results,
        key=lambda item: (
            item["status"] == "failed",
            item["summary"]["best_value"] if item["summary"]["best_value"] is not None else float("inf"),
        ),
    )
    return {"runs": results, "comparison_order": [item["name"] for item in ranking]}
