import os
import time

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide")
st.session_state.setdefault("job_id", None)
st.session_state.setdefault("result", None)
st.session_state.setdefault("messages", [])


def api(method: str, path: str, **kwargs) -> dict:
    kwargs.setdefault("timeout", 300)
    try:
        response = requests.request(method, f"{API_URL}{path}", **kwargs)
    except requests.RequestException:
        raise RuntimeError(f"Cannot reach the API at {API_URL}. Is it running?")
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(detail)
    return response.json()


def as_markdown(value) -> str:
    if isinstance(value, list):
        return "\n".join(f"- {item}" for item in value)
    return str(value or "Nothing found.")


with st.sidebar:
    st.header("Add a video")
    mode = st.radio("Source", ["YouTube URL", "Upload file"])
    url, upload = "", None
    if mode == "YouTube URL":
        url = st.text_input("YouTube URL")
    else:
        upload = st.file_uploader(
            "Audio or video file",
            type=["mp3", "mp4", "wav", "m4a", "mov", "mkv", "webm"],
        )
    language = st.selectbox("Language", ["english", "hinglish"])

    busy = st.session_state.job_id is not None and st.session_state.result is None
    if st.button("Process video", type="primary", use_container_width=True, disabled=busy):
        if not (url.strip() or upload):
            st.warning("Add a YouTube URL or a file first.")
        else:
            try:
                if upload:
                    job = api(
                        "POST", "/process/file",
                        files={"file": (upload.name, upload.getvalue())},
                        data={"language": language},
                    )
                else:
                    job = api("POST", "/process/url",
                              json={"url": url, "language": language})
                st.session_state.update(job_id=job["job_id"], result=None, messages=[])
                st.rerun()
            except RuntimeError as e:
                st.error(str(e))

st.title("🎬 AI Video Assistant")

job_id = st.session_state.job_id

if job_id and not st.session_state.result:
    with st.status("Processing your video. Long videos take a few minutes.") as status:
        try:
            while True:
                job = api("GET", f"/jobs/{job_id}")
                if job["status"] in {"completed", "failed"}:
                    break
                time.sleep(3)
        except RuntimeError as e:
            job = {"status": "failed", "error": str(e)}
        status.update(label=f"Processing {job['status']}")

    if job["status"] == "completed":
        st.session_state.result = job["result"]
    else:
        st.session_state.job_id = None
        st.error(f"Processing failed: {job['error']}")
        st.stop()
    st.rerun()

result = st.session_state.result
if not result:
    st.info("Add a YouTube link or upload a recording in the sidebar to get a summary, "
            "action items and a chat about the video.")
    st.stop()

st.subheader(result["title"])

sections = {
    "Summary": result["summary"],
    "Action items": result["action_items"],
    "Key decisions": result["key_decisions"],
    "Open questions": result["open_questions"],
    "Transcript": result["transcript"],
}
report = f"# {result['title']}\n\n" + "\n\n".join(
    f"## {name}\n{as_markdown(text)}" for name, text in sections.items()
)
st.download_button("Download report", report, "video_report.md", "text/markdown")

tabs = st.tabs([*sections, "Chat"])
for tab, (name, text) in zip(tabs, sections.items()):
    with tab:
        if name == "Transcript":
            st.text_area("Transcript", text, height=400, label_visibility="collapsed")
        else:
            st.markdown(as_markdown(text))

with tabs[-1]:
    history = st.container(height=420)
    for message in st.session_state.messages:
        history.chat_message(message["role"]).markdown(message["content"])

    question = st.chat_input("Ask about this video")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        history.chat_message("user").markdown(question)
        with history.chat_message("assistant"), st.spinner("Searching the transcript..."):
            try:
                answer = api("POST", f"/jobs/{job_id}/chat",
                             json={"question": question})["answer"]
            except RuntimeError as e:
                answer = f"⚠️ {e}"
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})