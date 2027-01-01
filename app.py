"""
Streamlit frontend for the AI Video Assistant.

Run with:
    streamlit run app.py

This UI calls the shared Python pipeline directly. server.py is a separate
optional FastAPI interface; you do not need to run it for this Streamlit UI.
"""

from pathlib import Path
import html

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from main import run_pipeline
from core.rag_engine import ask_question

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
)

# Keep styling lightweight so the application remains easy to maintain.
st.markdown("""
<style>
.stApp { background: #0b0d14; color: #eef0f7; }
[data-testid="stSidebar"] { background: #121522; }
h1, h2, h3 { color: #f2edff; }
.block-container { padding-top: 2rem; }
div[data-testid="stMetric"] {
    background: #171b2a; border: 1px solid #30364b;
    padding: 12px; border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# Initialise session variables once per browser session.
if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("🎬 AI Video Assistant")
st.caption("Transcribe · Summarise · Extract decisions · Chat with video content")

with st.sidebar:
    st.header("Input")
    input_mode = st.radio("Source type", ["YouTube URL", "Local file"])
    language = st.selectbox("Transcription language", ["english", "hinglish"])

    uploaded_file = None
    if input_mode == "YouTube URL":
        source = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )
    else:
        uploaded_file = st.file_uploader(
            "Choose audio/video file",
            type=["mp3", "mp4", "wav", "m4a", "mov", "mkv", "webm"],
        )
        source = ""

    analyse = st.button("Analyse video", type="primary", use_container_width=True)

    if st.button("Clear current session", use_container_width=True):
        st.session_state.result = None
        st.session_state.chat_history = []
        st.rerun()

if analyse:
    if input_mode == "YouTube URL" and not source.strip():
        st.error("Enter a YouTube URL first.")
    elif input_mode == "Local file" and uploaded_file is None:
        st.error("Upload an audio or video file first.")
    else:
        temporary_path = None
        try:
            if uploaded_file is not None:
                upload_dir = Path("uploads")
                upload_dir.mkdir(exist_ok=True)
                # Use a random name rather than trusting the uploaded filename.
                import uuid
                suffix = Path(uploaded_file.name).suffix.lower()
                temporary_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
                temporary_path.write_bytes(uploaded_file.getbuffer())
                pipeline_source = str(temporary_path)
            else:
                pipeline_source = source.strip()

            st.session_state.result = None
            st.session_state.chat_history = []

            with st.spinner(
                "Processing audio, transcribing, summarising and indexing. "
                "Long videos may take several minutes..."
            ):
                st.session_state.result = run_pipeline(pipeline_source, language)

            st.success("Analysis completed.")
        except Exception as exc:
            st.error(f"Processing failed: {exc}")
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

if st.session_state.result:
    result = st.session_state.result

    st.header(result["title"])
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Summary")
        st.markdown(result["summary"])
    with right:
        st.subheader("Transcript")
        st.download_button(
            "Download transcript (.txt)",
            data=result["transcript"],
            file_name="transcript.txt",
            mime="text/plain",
        )
        with st.expander("View full transcript"):
            st.text(result["transcript"])

    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("✅ Action items")
        st.markdown(result["action_items"])
    with col2:
        st.subheader("🔑 Key decisions")
        st.markdown(result["key_decisions"])
    with col3:
        st.subheader("❓ Open questions")
        st.markdown(result["open_questions"])

    st.divider()
    st.subheader("💬 Chat with this video")

    # Use native Streamlit chat components instead of interpolating user/LLM
    # text into unsafe HTML. This also avoids HTML/script injection risks.
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask something about the video...")
    if question:
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript..."):
                try:
                    answer = ask_question(result["rag_chain"], question)
                except Exception as exc:
                    answer = f"Unable to answer right now: {exc}"
            st.markdown(answer)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )
else:
    st.info("Choose a YouTube URL or upload a local file from the sidebar to begin.")
