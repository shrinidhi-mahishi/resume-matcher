from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.matcher import SAMPLE_JD, SAMPLE_RESUME, match_resume_to_jd

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Resume Matcher",
    description="Semantic resume ↔ JD matching with skill gaps and ATS-style scoring.",
    version="0.1.0",
)


class MatchIn(BaseModel):
    resume: str = Field(..., min_length=20)
    jd: str = Field(..., min_length=20)


@app.get("/health")
def health():
    return {"ok": True, "service": "resume-matcher"}


@app.get("/api/samples")
def samples():
    return {"resume": SAMPLE_RESUME.strip(), "jd": SAMPLE_JD.strip()}


@app.post("/api/match")
def match(body: MatchIn):
    return match_resume_to_jd(body.resume, body.jd)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
