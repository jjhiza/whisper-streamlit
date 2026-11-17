from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel

MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3", "turbo")

COMPUTE_TYPES = {
    "cpu": ("int8", "float32"),
    "cuda": ("float16", "int8_float16", "int8", "float32"),
}

LANGUAGES = {
    "Auto-detect": None,
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Dutch": "nl",
    "Polish": "pl",
    "Russian": "ru",
    "Ukrainian": "uk",
    "Chinese": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "Arabic": "ar",
    "Hindi": "hi",
    "Turkish": "tr",
    "Vietnamese": "vi",
}


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    text: str
    segments: tuple[Segment, ...]
    language: str | None = None
    language_probability: float | None = None
    duration: float | None = None


def load_model(
    model_size: str,
    device: str = "cpu",
    compute_type: str = "int8",
    cache_dir: str | None = None,
) -> WhisperModel:
    download_root = cache_dir or os.getenv("WHISPER_CACHE_DIR") or None
    return WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        download_root=download_root,
    )


def transcribe_audio(
    model: WhisperModel,
    audio: bytes,
    *,
    suffix: str = ".wav",
    language: str | None = None,
    task: str = "transcribe",
    vad_filter: bool = True,
    word_timestamps: bool = False,
    beam_size: int = 5,
) -> Transcript:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(audio)
        audio_path = Path(handle.name)

    try:
        segment_iterator, info = model.transcribe(
            str(audio_path),
            language=language,
            task=task,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            beam_size=beam_size,
        )
        segments = tuple(
            Segment(start=segment.start, end=segment.end, text=segment.text.strip())
            for segment in segment_iterator
        )
    finally:
        audio_path.unlink(missing_ok=True)

    return Transcript(
        text=" ".join(segment.text for segment in segments).strip(),
        segments=segments,
        language=getattr(info, "language", None),
        language_probability=getattr(info, "language_probability", None),
        duration=getattr(info, "duration", None),
    )


def format_txt(transcript: Transcript) -> str:
    return f"{transcript.text}\n" if transcript.text else ""


def format_srt(transcript: Transcript) -> str:
    blocks = [
        f"{index}\n{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}\n{segment.text}"
        for index, segment in enumerate(transcript.segments, start=1)
    ]
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d},{milliseconds:03d}"
