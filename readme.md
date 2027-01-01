# AI Video Assistant

Turn a YouTube video or local audio/video file into a transcript, title,
summary, action items, key decisions and open questions. Ask questions about
the transcript using Retrieval-Augmented Generation (RAG).

## Features

- YouTube URL and local audio/video input
- English transcription using local Whisper
- Hinglish speech-to-text translation using Sarvam
- Audio normalisation and chunked transcription
- LLM-generated title and Map-Reduce summary
- Extraction of action items, decisions and open questions
- ChromaDB vector store with semantic retrieval
- Chat with the transcript using a Groq-hosted model
- Streamlit frontend, CLI and optional FastAPI backend
- Temporary audio chunk cleanup and basic retry handling

## Project structure

```text
AI-Video-Assistant/
├── core/
│   ├── __init__.py
│   ├── extractor.py
│   ├── rag_engine.py
│   ├── summarizer.py
│   ├── transcriber.py
│   └── vector_store.py
├── utils/
│   ├── __init__.py
│   └── audio_processor.py
├── uploads/
│   └── .gitkeep
├── vector_db/              # Created automatically; do not commit
├── .env                    # Local API keys; do not commit
├── .env.example
├── .gitignore
├── app.py                  # Streamlit frontend
├── main.py                 # Shared pipeline and CLI
├── requirements.txt
├── server.py               # Optional FastAPI backend
└── README.md
```

## Prerequisites

- Python 3.10 or 3.11 recommended
- FFmpeg installed and available on PATH
- Groq API key
- Sarvam API key only if using Hinglish transcription

## Installation (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create `.env` by copying `.env.example`, then add real API keys.

Do not commit `.env` or share its contents.

## Run the Streamlit frontend

```powershell
streamlit run app.py
```

The Streamlit app runs the shared pipeline directly. The FastAPI server is
not required for this mode.

## Run the optional FastAPI backend

Terminal 1:

```powershell
uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Run the command-line version

```powershell
python main.py
```

## Important implementation notes

- Whisper runs locally and can be slow on CPU.
- Sarvam is used only for the Hinglish option in this version.
- The RAG collection is stored in `vector_db/`.
- Each newly processed video receives a unique collection name.
- The FastAPI job dictionary is in memory and is cleared when the server restarts.
- The current FastAPI server is a development baseline, not a secured public
  production service.
- The current RAG retriever uses top-4 similarity search. It does not yet
  implement hybrid search, reranking, timestamps or conversational memory.

## Troubleshooting

**FFmpeg not found**
Install FFmpeg and add its `bin` directory to the Windows PATH. Restart the
terminal after changing PATH.

**Groq authentication/model error**
Check `GROQ_API_KEY` and confirm the model configured in `GROQ_MODEL` is
available to your Groq account.

**Hugging Face model download fails**
The first embedding-model use downloads the model. Ensure internet access is
available. Later runs normally reuse the local cache.

**Whisper is slow**
Try a smaller model by setting `WHISPER_MODEL=tiny` or `base` in `.env`.
Accuracy may decrease.

**Sarvam transcription fails**
Check `SARVAM_API_KEY`, account quota and the current Sarvam API model name.

**Port already in use**
Use another port, for example `uvicorn server:app --port 8001`.
