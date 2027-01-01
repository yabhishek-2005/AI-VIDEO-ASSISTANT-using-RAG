"""
Audio input utilities.

Supported inputs:
1. YouTube URL: yt-dlp downloads the audio and FFmpeg converts it to WAV.
2. ## Local audio/video file: pydub/FFmpeg converts it to WAV.

The pipeline normalises audio to mono, 16 kHz WAV and splits it into
manageable chunks. The temporary full WAV is deleted after chunking.
The caller is responsible for deleting the returned chunk files.
"""

from pathlib import Path ## for path related operations on system
from urllib.parse import urlparse ## for parsing url 
import os ## for file operations

import yt_dlp ## for downloading youtube videos
from pydub import AudioSegment ## for audio processing

DOWNLOAD_DIR = Path("downloads") ## directory where we download audio
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True) ## creating directory if not exists

# Whisper and most speech APIs work well with mono 16 kHz audio.
TARGET_SAMPLE_RATE = 16_000 ## target sample rate 
DEFAULT_CHUNK_MINUTES = 10 ## default chunk duration


def is_youtube_url(source: str) -> bool: 
    """Return True only for common YouTube hostnames."""
    host = (urlparse(source).hostname or "").lower()
    return host in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


def download_youtube_audio(url: str) -> str:
    """Download YouTube audio and return the actual WAV filepath."""
    options = {
        "format": "bestaudio/best", ## best audio format
        "outtmpl": str(DOWNLOAD_DIR / "%(id)s.%(ext)s"), ## output template for the downloaded file
        "postprocessors": [{
            "key": "FFmpegExtractAudio", ## extract audio using ffmpeg
            "preferredcodec": "wav", ## convert to wav
        }],
        "quiet": True, ## silence the unnecessary noises
        "noplaylist": True, ## do not download playlist
    }

    with yt_dlp.YoutubeDL(options) as downloader: ## download the audio
        info = downloader.extract_info(url, download=True)
        # prepare_filename() gives the pre-postprocessor name. Replace its
        # suffix with .wav because FFmpegExtractAudio creates that output.
        original_path = Path(downloader.prepare_filename(info))
        wav_path = original_path.with_suffix(".wav")

    if not wav_path.exists():
        raise FileNotFoundError(f"YouTube audio conversion did not create: {wav_path}")
    return str(wav_path)


def convert_to_wav(input_path: str) -> str:
    """Convert a local audio/video file to mono, 16 kHz WAV."""
    source = Path(input_path) 
    if not source.is_file(): ## checking if the input file exists
        raise FileNotFoundError(f"Input file does not exist: {source}")

    output_path = source.with_name(f"{source.stem}_converted.wav") ## creating the output path
    audio = AudioSegment.from_file(str(source)) ## loading the audio file
    audio = audio.set_channels(1).set_frame_rate(TARGET_SAMPLE_RATE) ## setting the audio to mono and target sample rate
    audio.export(str(output_path), format="wav") ## exporting the audio to wav format
    return str(output_path) ## returning the path of the converted audio file


def chunk_audio(wav_path: str, chunk_minutes: int = DEFAULT_CHUNK_MINUTES) -> list[str]:
    """Split WAV into fixed-duration chunks; the final chunk may be shorter."""
    if chunk_minutes <= 0: ## checking if the chunk_minutes is greater than zero
        raise ValueError("chunk_minutes must be greater than zero")

    audio = AudioSegment.from_wav(wav_path) ## loading the audio file
    if len(audio) == 0: ## checking if the audio file is empty
        raise ValueError("The supplied audio file is empty.")

    chunk_ms = chunk_minutes * 60 * 1000 ## calculating the chunk size in milliseconds
    chunks = [] ## list to store the chunk paths

    for index, start_ms in enumerate(range(0, len(audio), chunk_ms)): ## iterating over the audio file in chunks
        chunk = audio[start_ms:start_ms + chunk_ms] ## slicing the audio into chunks
        chunk_path = f"{wav_path}.chunk_{index}.wav" ## creating the path for the chunk file
        chunk.export(chunk_path, format="wav") ## exporting the chunk to a file
        chunks.append(chunk_path) 

    return chunks


def process_input(source: str, chunk_minutes: int = DEFAULT_CHUNK_MINUTES) -> list[str]:
    """
    Prepare an input source and return audio chunk paths.

    The temporary full WAV is removed after chunks are created. Chunk files
    remain until the caller finishes transcription and calls cleanup_chunks().
    """
    source = source.strip()
    if not source:
        raise ValueError("Please provide a YouTube URL or a local file path.")

    if is_youtube_url(source):
        wav_path = download_youtube_audio(source)
    elif source.startswith(("http://", "https://")):
        raise ValueError("Only YouTube URLs are supported. Please use a YouTube link.")
    else:
        wav_path = convert_to_wav(source) 

    try:
        return chunk_audio(wav_path, chunk_minutes=chunk_minutes)
    finally: 
        # Keep the user's original local file untouched; remove only the
        # intermediate WAV created/downloaded by this module.
        try:
            Path(wav_path).unlink(missing_ok=True) ## removing the temporary wav file
        except OSError:
            pass 


def cleanup_chunks(chunks: list[str]) -> None: ## function to clean up the chunk files
    """Delete temporary chunk files, even if transcription raised an error."""
    for chunk_path in chunks: 
        try:
            Path(chunk_path).unlink(missing_ok=True) ## removing the chunk files
        except OSError as exc:
            print(f"Warning: could not remove temporary chunk {chunk_path}: {exc}") ## printing a warning if the chunk file cannot be removed
