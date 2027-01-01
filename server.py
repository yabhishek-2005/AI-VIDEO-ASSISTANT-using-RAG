"""
Optional FastAPI backend.

Run:
    uvicorn server:app --reload --host 127.0.0.1 --port 8000

Endpoints:
    GET  /health
    POST /process/url
    POST /process/file
    GET  /jobs/{job_id}
    POST /jobs/{job_id}/chat

This is a simple single-process development backend. Job state is in memory;
it is not suitable for public multi-instance production deployment.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import shutil
import uuid

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from main import run_pipeline
from core.rag_engine import ask_question

app = FastAPI(title="AI Video Assistant API", version="1.0.0")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".mov", ".mkv", ".webm"}
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}

# One worker prevents multiple large Whisper jobs from competing for memory.
executor = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}


class UrlRequest(BaseModel):
    url: str
    language: str = "english"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


def _validate_language(language: str) -> str:
    language = language.lower().strip()
    if language not in {"english", "hinglish"}:
        raise HTTPException(422, "language must be 'english' or 'hinglish'.")
    return language


def _run_job(job_id: str, source: str, language: str, uploaded_path: Path | None):
    """Background worker: process one video and retain the in-memory RAG chain."""
    job = jobs[job_id]
    job["status"] = "processing"

    try:
        result = run_pipeline(source, language)
        job["rag_chain"] = result.pop("rag_chain")
        job["result"] = result
        job["status"] = "completed"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
    finally:
        if uploaded_path is not None:
            uploaded_path.unlink(missing_ok=True)


def _create_job(source: str, language: str, uploaded_path: Path | None = None):
    language = _validate_language(language)
    job_id = uuid.uuid4().hex
    jobs[job_id] = {
        "status": "queued",
        "result": None,
        "error": None,
        "rag_chain": None,
    }
    executor.submit(_run_job, job_id, source, language, uploaded_path)
    return {"job_id": job_id, "status": "queued"}


def _get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    return job


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/process/url", status_code=202)
def process_url(request: UrlRequest):
    url = request.url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in YOUTUBE_HOSTS:
        raise HTTPException(422, "Enter a valid YouTube URL.")
    return _create_job(url, request.language)


@app.post("/process/file", status_code=202)
def process_file(
    file: UploadFile = File(...),
    language: str = Form("english"),
):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type: {extension or 'none'}.")

    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{extension}"
    try:
        with path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        file.file.close()

    return _create_job(str(path), language, path)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = _get_job(job_id)
    # Never expose the in-memory LangChain object in JSON responses.
    return {
        "status": job["status"],
        "result": job["result"],
        "error": job["error"],
    }


@app.post("/jobs/{job_id}/chat")
def chat(job_id: str, request: ChatRequest):
    job = _get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "The video has not finished processing.")
    if not request.question.strip():
        raise HTTPException(422, "Question cannot be empty.")

    try:
        answer = ask_question(job["rag_chain"], request.question)
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(502, f"Could not answer the question: {exc}")
