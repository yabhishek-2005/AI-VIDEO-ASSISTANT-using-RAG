"""
Main application pipeline and command-line entry point.

The Streamlit UI and FastAPI backend both reuse run_pipeline(), so the
transcription/summarisation logic is maintained in one place.
"""

import os
import time

from dotenv import load_dotenv

# Load .env before importing modules that read model/API configuration.
load_dotenv()

from utils.audio_processor import process_input, cleanup_chunks
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from core.rag_engine import build_rag_chain, ask_question


def call_with_retry(function, *args, retries: int = 3, base_delay: int = 2):
    """
    Retry rate-limit and temporary service errors.

    Exponential backoff: 2, 4, 8 seconds by default.
    Non-retryable errors are raised immediately.
    """
    for attempt in range(retries):
        try:
            return function(*args)
        except Exception as exc:
            message = str(exc).lower()
            retryable = (
                "429" in message
                or "rate_limit" in message
                or "rate limit" in message
                or "503" in message
                or "502" in message
                or "504" in message
                or "timeout" in message
            )
            if not retryable or attempt == retries - 1:
                raise

            wait_seconds = base_delay * (2 ** attempt)
            print(f"Temporary provider error. Retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)


def run_pipeline(source: str, language: str = "english") -> dict:
    """Run audio preparation, transcription, analysis and RAG indexing."""
    language = language.lower().strip()
    if language not in {"english", "hinglish"}:
        raise ValueError("language must be 'english' or 'hinglish'.")

    print("Starting AI Video Assistant...")
    chunks = []

    try:
        # Stage 1: prepare audio and create temporary chunks.
        chunks = process_input(source)

        # Stage 2: speech-to-text. Chunks are cleaned in finally below.
        transcript = transcribe_all(chunks, language)
        if not transcript:
            raise RuntimeError("No transcript was generated.")

        # Stage 3: independent LLM analysis tasks.
        # Kept sequential deliberately to avoid exhausting API rate limits.
        title = call_with_retry(generate_title, transcript)
        summary = call_with_retry(summarize, transcript)
        action_items = call_with_retry(extract_action_items, transcript)
        decisions = call_with_retry(extract_key_decisions, transcript)
        questions = call_with_retry(extract_questions, transcript)

        # Stage 4: build the per-video vector store and RAG chain.
        rag_chain = call_with_retry(build_rag_chain, transcript)

        return {
            "title": title,
            "transcript": transcript,
            "summary": summary,
            "action_items": action_items,
            "key_decisions": decisions,
            "open_questions": questions,
            "rag_chain": rag_chain,
        }
    finally:
        # Temporary audio chunks are removed even if any stage fails.
        cleanup_chunks(chunks)


if __name__ == "__main__":
    source = input("YouTube URL or local audio/video path: ").strip()
    language = input("Language (english/hinglish) [english]: ").strip() or "english"

    result = run_pipeline(source, language)

    print("\n" + "=" * 65)
    print(f"TITLE\n{result['title']}")
    print(f"\nSUMMARY\n{result['summary']}")
    print(f"\nACTION ITEMS\n{result['action_items']}")
    print(f"\nKEY DECISIONS\n{result['key_decisions']}")
    print(f"\nOPEN QUESTIONS\n{result['open_questions']}")
    print("=" * 65)

    print("\nChat with the video. Type 'exit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if question:
            print("\nAssistant:", ask_question(result["rag_chain"], question))
