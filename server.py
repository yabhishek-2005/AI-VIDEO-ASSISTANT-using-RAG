import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from core.rag_engine import ask_question
from main import run_pipeline  # rename if your pipeline file has another name

app = FastAPI(title="AI Video Assistant API")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
ALLOWED_EXT = {".mp3", ".mp4", ".wav", ".m4a", ".mov", ".mkv", ".webm"}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}

# One worker: videos are processed one at a time, which helps with rate limits
executor = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}  # in memory, so cleared when the server restarts


class UrlRequest(BaseModel):
    url: str
    language: str = "english"


class ChatRequest(BaseModel):
    question: str


def run_job(job_id: str, source: str, language: str, file_path: Path | None):
    job = jobs[job_id]
    job["status"] = "processing"
    try:
        result = run_pipeline(source, language)
        job["rag_chain"] = result.pop("rag_chain")  # not JSON serializable
        job["result"] = result
        job["status"] = "completed"
    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)
    finally:
        if file_path:
            file_path.unlink(missing_ok=True)


def create_job(source: str, language: str, file_path: Path | None = None) -> dict:
    if language not in {"english", "hinglish"}:
        raise HTTPException(422, "language must be 'english' or 'hinglish'")
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"status": "queued", "result": None, "error": None}
    executor.submit(run_job, job_id, source, language, file_path)
    return {"job_id": job_id, "status": "queued"}


def get_job(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process/url", status_code=202)
def process_url(req: UrlRequest):
    parsed = urlparse(req.url.strip())
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in YOUTUBE_HOSTS:
        raise HTTPException(422, "Enter a valid YouTube URL")
    return create_job(req.url.strip(), req.language)


@app.post("/process/file", status_code=202)
def process_file(file: UploadFile = File(...), language: str = Form("english")):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type: {ext or 'none'}")
    if language not in {"english", "hinglish"}:
        raise HTTPException(422, "language must be 'english' or 'hinglish'")
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    with path.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return create_job(str(path), language, path)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = get_job(job_id)
    return {k: job[k] for k in ("status", "result", "error")}


@app.post("/jobs/{job_id}/chat")
def chat(job_id: str, req: ChatRequest):
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "The video is not processed yet")
    if not req.question.strip():
        raise HTTPException(422, "Question is empty")
    try:
        return {"answer": str(ask_question(job["rag_chain"], req.question))}
    except Exception as e:
        raise HTTPException(502, f"Could not answer: {e}")