"""
Speech-to-text module.

English:
    Uses the local OpenAI Whisper package.

Hinglish:
    Sends short WAV pieces to Sarvam's speech-to-text-translate endpoint.
    The API response is expected to be an English transcript.

The Whisper model is loaded lazily once per Python process, avoiding repeated
model downloads/initialisation for every audio chunk.
"""

from pathlib import Path 
import os
import time

import requests  ## for sending requests to the API
import whisper ## for the whisper model
from pydub import AudioSegment ## for audio processing

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")
SARVAM_URL = "https://api.sarvam.ai/speech-to-text-translate"

# The synchronous endpoint accepts up to 30 seconds. 25 seconds leaves margin.
SARVAM_PIECE_SECONDS = 25 
SARVAM_RETRIES = 3 #retries if request fails

_whisper_model = None #initializing the whisper model


def load_whisper_model():
    """Load Whisper only on the first request, then reuse it."""
    global _whisper_model
    if _whisper_model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL}")
        _whisper_model = whisper.load_model(WHISPER_MODEL)
    return _whisper_model


def transcribe_chunk_whisper(chunk_path: str) -> str:
    """Transcribe one WAV chunk locally using Whisper."""
    result = load_whisper_model().transcribe( 
        chunk_path,
        task="transcribe",
        fp16=False,  # CPU-safe; avoids requiring half-precision GPU support.
    )
    return (result.get("text") or "").strip() ## transcribing the audio chunk using whisper


def _send_to_sarvam(piece_path: str) -> str:
    """Send one short WAV file to Sarvam and return its transcript."""
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is missing. Add it to your .env file.")

    headers = {"api-subscription-key": SARVAM_API_KEY}
    data = {"model": SARVAM_MODEL, "with_diarization": "false"}

    # Retry only transient failures. Authentication/validation errors should
    # fail immediately rather than repeatedly sending an invalid request.
    for attempt in range(SARVAM_RETRIES):
        try:
            with open(piece_path, "rb") as audio_file:
                response = requests.post(
                    SARVAM_URL,
                    headers=headers,
                    files={"file": (Path(piece_path).name, audio_file, "audio/wav")},
                    data=data,
                    timeout=120, ## setting timeout for the request
                )

            if response.status_code == 429 or response.status_code >= 500:
                if attempt < SARVAM_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue

            response.raise_for_status()
            transcript = response.json().get("transcript", "")
            if not transcript:
                raise RuntimeError("Sarvam returned an empty transcript.")
            return transcript.strip()

        except (requests.Timeout, requests.ConnectionError):
            if attempt == SARVAM_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)

    raise RuntimeError("Sarvam transcription failed after retries.")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """Split a long chunk into 25-second pieces and transcribe them in order."""
    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    transcripts = []

    for index, start_ms in enumerate(range(0, len(audio), piece_ms)):
        piece_path = f"{chunk_path}.sarvam_{index}.wav"
        audio[start_ms:start_ms + piece_ms].export(piece_path, format="wav")
        try:
            print(f"Sarvam piece {index + 1}...")
            text = _send_to_sarvam(piece_path)
            if text:
                transcripts.append(text)
        finally:
            Path(piece_path).unlink(missing_ok=True)

    return " ".join(transcripts).strip()


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """Route a chunk to the selected transcription provider."""
    language = language.lower().strip()
    if language == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    if language == "english":
        return transcribe_chunk_whisper(chunk_path)
    raise ValueError("language must be 'english' or 'hinglish'.")


def transcribe_all(chunks: list[str], language: str = "english") -> str:
    """Transcribe all chunks sequentially and join them in their original order."""
    if not chunks:
        raise ValueError("No audio chunks were supplied for transcription.")

    transcript_parts = []
    print(f"Using {'Sarvam AI' if language == 'hinglish' else 'Whisper'}.")

    for index, chunk_path in enumerate(chunks, start=1):
        print(f"Transcribing chunk {index}/{len(chunks)}...")
        text = transcribe_chunk(chunk_path, language)
        if text:
            transcript_parts.append(text)

    transcript = " ".join(transcript_parts).strip()
    if not transcript:
        raise RuntimeError("Transcription completed but returned no text.")
    return transcript
