from __future__ import annotations

import os
import time
from pathlib import Path

import streamlit as st

from transcribe import (
    COMPUTE_TYPES,
    LANGUAGES,
    MODEL_SIZES,
    available_local_models,
    format_srt,
    format_timestamp,
    format_txt,
    load_model,
    resolve_cache_dir,
    transcribe_audio,
)

st.set_page_config(page_title="Whisper Speech to Text", layout="wide")

MIME_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def default_index(options, value: str) -> int:
    options = tuple(options)
    try:
        return options.index(value)
    except ValueError:
        return 0


def audio_bytes(source) -> bytes | None:
    if source is None:
        return None
    if hasattr(source, "getvalue"):
        return source.getvalue()
    return source.read()


@st.cache_resource(show_spinner="Loading Whisper model...")
def cached_model(model_size: str, device: str, compute_type: str):
    return load_model(model_size, device=device, compute_type=compute_type)


st.title("Whisper Speech to Text")
st.caption("Local-first transcription powered by faster-whisper.")

local_models = set(available_local_models())

with st.sidebar:
    st.header("Transcription settings")
    model_size = st.selectbox(
        "Model",
        MODEL_SIZES,
        index=default_index(MODEL_SIZES, os.getenv("WHISPER_MODEL") or "small"),
        format_func=lambda size: size if size in local_models else f"{size} (not downloaded)",
        help="Larger models are more accurate but slower and use more memory.",
    )
    model_installed = model_size in local_models
    if not model_installed:
        st.warning(
            f"Model `{model_size}` was not found in `{resolve_cache_dir()}`. "
            f"Run `python3 download_models.py {model_size}` (or `--all`) to install it locally."
        )
    device = st.selectbox(
        "Device",
        ("cpu", "cuda"),
        index=default_index(("cpu", "cuda"), os.getenv("WHISPER_DEVICE") or "cpu"),
    )
    compute_types = COMPUTE_TYPES[device]
    compute_type = st.selectbox(
        "Compute type",
        compute_types,
        index=default_index(
            compute_types,
            os.getenv("WHISPER_COMPUTE_TYPE") or ("int8" if device == "cpu" else "float16"),
        ),
    )
    language_label = st.selectbox(
        "Language",
        tuple(LANGUAGES),
        index=0,
    )
    task = st.radio("Task", ("transcribe", "translate"), horizontal=True)
    can_run_task = model_size != "turbo" or task != "translate"
    if not can_run_task:
        st.warning("Turbo supports transcription. Select another model to translate into English.")
    vad_filter = st.checkbox("Filter silence (VAD)", value=True)
    word_timestamps = st.checkbox("Word-level timestamps", value=False)
    beam_size = st.slider("Beam size", min_value=1, max_value=10, value=5)

source = st.radio("Audio source", ("Upload a file", "Record with microphone"), horizontal=True)
upload = None
suffix = ".wav"
stem = "recording"

if source == "Upload a file":
    upload = st.file_uploader(
        "Choose an audio file",
        type=("wav", "mp3", "m4a", "flac", "ogg", "webm", "mp4"),
    )
    if upload is not None:
        suffix = Path(upload.name).suffix.lower() or ".wav"
        stem = Path(upload.name).stem
else:
    upload = st.audio_input("Record a voice message")
    suffix = ".wav"

data = audio_bytes(upload)

if data is not None:
    st.audio(data, format=MIME_TYPES.get(suffix, "audio/wav"))

request = (
    source,
    upload.file_id if upload is not None else None,
    model_size,
    device,
    compute_type,
    language_label,
    task,
    vad_filter,
    word_timestamps,
    beam_size,
)
completed = st.session_state.get("completed_transcription")
if completed is not None and completed[0] != request:
    del st.session_state["completed_transcription"]
    completed = None

run = st.button(
    "Transcribe",
    type="primary",
    disabled=data is None or not model_installed or not can_run_task,
)

if run and data is not None:
    st.session_state.pop("completed_transcription", None)
    completed = None
    try:
        started = time.perf_counter()
        model = cached_model(model_size, device, compute_type)
        result = transcribe_audio(
            model,
            data,
            suffix=suffix,
            language=LANGUAGES[language_label],
            task=task,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
        )
        elapsed = time.perf_counter() - started
        completed = (request, result, elapsed)
        st.session_state["completed_transcription"] = completed
    except Exception as exc:
        st.error(f"Transcription failed: {exc}")

if completed is not None:
    _, result, elapsed = completed
    st.subheader("Transcript")
    st.text_area("Text", value=result.text, height=220)

    language_col, duration_col, segments_col, time_col = st.columns(4)
    language_col.metric("Language", result.language or "unknown")
    duration_col.metric("Audio duration", f"{result.duration:.1f}s" if result.duration else "—")
    segments_col.metric("Segments", len(result.segments))
    time_col.metric("Processing time", f"{elapsed:.1f}s")

    text_data = format_txt(result)
    srt_data = format_srt(result)
    txt_col, srt_col = st.columns(2)
    txt_col.download_button(
        "Download .txt",
        data=text_data,
        file_name=f"{stem}.txt",
        mime="text/plain",
        key="download-txt",
    )
    srt_col.download_button(
        "Download .srt",
        data=srt_data,
        file_name=f"{stem}.srt",
        mime="application/x-subrip",
        key="download-srt",
    )

    with st.expander("Timestamped segments"):
        for index, segment in enumerate(result.segments, start=1):
            st.markdown(
                f"**{index}. {format_timestamp(segment.start)} - "
                f"{format_timestamp(segment.end)}** {segment.text}"
            )
elif data is None:
    st.info("Upload an audio file or record a voice message to get started.")
