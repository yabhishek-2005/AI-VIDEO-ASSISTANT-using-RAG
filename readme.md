# 🎬 AI Video Assistant

Turn a YouTube video or a local recording into a title, summary, action items, key decisions and open questions, then chat with its content using Retrieval-Augmented Generation (RAG).

## ✨ Features

- **Two input types:** YouTube URL or local audio/video file
- **Two language options:** English and Hinglish
- **Transcription** of the audio, processed in chunks
- **Auto-generated title and summary**
- **Extraction** of action items, key decisions and open questions
- **Chat with the video** through a RAG pipeline
- **Three ways to use it:** command line, REST API (FastAPI) and web UI (Streamlit)
- **Rate-limit handling:** retries with an increasing wait on `429` errors

## 🏗️ How it works

```mermaid
flowchart TD
    A[YouTube URL or local file] --> B[Audio processing and chunking]
    B --> C[Transcription]
    C --> D[Title and summary]
    C --> E[Action items, decisions, questions]
    C --> F[RAG chain and vector store]
    F --> G[Chat with the video]
```

## 📁 Project structure

```
AI-Video-Assistant/
├── core/
│   ├── extractor.py        # Action items, key decisions, open questions
│   ├── rag_engine.py       # Builds the RAG chain and answers questions
│   ├── summarizer.py       # Title and summary generation
│   ├── transcriber.py      # Audio chunks to text
│   └── vector_store.py     # Vector store setup and retrieval
├── utils/
│   └── audio_processor.py  # Input handling and audio chunking
├── downloades/             # Downloaded media
├── uploads/                # Files uploaded by users
├── vector_db/              # Persisted vector database
├── main.py                 # Pipeline and command-line entry point
├── server.py               # FastAPI backend
├── streamlit_app.py        # Streamlit web UI
├── app.py
├── test.py
├── Requirements.txt
├── .env                    # API keys (never commit)
└── .gitignore
```

## ⚙️ Setup

### Prerequisites

- Python 3.10 or newer
- [FFmpeg](https://ffmpeg.org/download.html) available on your `PATH`, for audio processing
- API key(s) for your model provider

### Installation

```bash
git clone https://github.com/yabhishek-2005/AI-VIDEO-ASSISTANT-using-RAG.git
cd AI-VIDEO-ASSISTANT-using-RAG

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r Requirements.txt
```

### Environment variables

Create a `.env` file in the project root:

```env
# Replace with the key names your code reads
YOUR_PROVIDER_API_KEY=your_key_here
```

## 🚀 Usage

### Command line

```bash
python main.py
```

```
Enter YouTube URL or local file path: <url or path>
Language (english/hinglish): english
```

After the results are printed, ask questions about the video. Type `exit`, `quit` or `q` to stop.

### Web app

Start the backend and the UI in two terminals:

```bash
# Terminal 1
uvicorn server:app --port 8000

# Terminal 2
streamlit run streamlit_app.py
```

- Web UI: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

To point the UI at a different backend, set the `API_URL` environment variable.

## 🔌 API reference

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Health check |
| POST | `/process/url` | Process a YouTube URL |
| POST | `/process/file` | Process an uploaded file |
| GET | `/jobs/{job_id}` | Job status and results |
| POST | `/jobs/{job_id}/chat` | Ask a question about the video |

Supported uploads: `mp3`, `mp4`, `wav`, `m4a`, `mov`, `mkv`, `webm`.

### Example

```bash
# 1. Start a job
curl -X POST http://localhost:8000/process/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://youtu.be/VIDEO_ID", "language": "english"}'

# 2. Check status: queued, processing, completed or failed
curl http://localhost:8000/jobs/JOB_ID

# 3. Ask a question
curl -X POST http://localhost:8000/jobs/JOB_ID/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the main decisions?"}'
```

## 🛠️ Troubleshooting

| Problem | Fix |
| --- | --- |
| `429` or rate-limit errors | The pipeline retries automatically. If it still fails, wait or check your quota. |
| FFmpeg not found | Install FFmpeg and add it to your `PATH`. |
| UI cannot reach the API | Make sure the backend is running on port 8000. |
| Job not found | Jobs are held in memory and are lost when the server restarts. Process the video again. |

## ⚠️ Limitations

- The API processes one video at a time.
- Job results and RAG chains are not saved across server restarts.
- There is no authentication, so do not expose the API publicly as it is.

## 🗺️ Roadmap

- [ ] Persist jobs in a database
- [ ] Add authentication
- [ ] Show step-by-step progress in the UI
- [ ] Add Docker support

## 🤝 Contributing

Pull requests are welcome. For larger changes, open an issue first.
