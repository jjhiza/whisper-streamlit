from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel

MODEL_SIZES = ("tiny", "base", "small", "medium", "large-v3", "turbo")

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "model_cache"
REQUIRED_MODEL_FILES = ("config.json", "model.bin", "tokenizer.json")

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


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    configured = cache_dir or os.getenv("WHISPER_CACHE_DIR")
    return Path(configured).expanduser() if configured else DEFAULT_CACHE_DIR


def is_valid_model_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not all((path / name).is_file() for name in REQUIRED_MODEL_FILES):
        return False
    return any(entry.is_file() for entry in path.glob("vocabulary.*"))


def available_local_models(cache_dir: str | Path | None = None) -> tuple[str, ...]:
    root = resolve_cache_dir(cache_dir)
    return tuple(size for size in MODEL_SIZES if is_valid_model_dir(root / size))


def resolve_local_model_path(
    model_size: str,
    cache_dir: str | Path | None = None,
) -> Path:
    direct_path = Path(model_size).expanduser()
    if is_valid_model_dir(direct_path):
        return direct_path

    root = resolve_cache_dir(cache_dir)
    candidate = root / model_size
    if is_valid_model_dir(candidate):
        return candidate

    raise FileNotFoundError(
        f"Model '{model_size}' is not installed in local cache '{candidate}'. "
        f"Run `python3 download_models.py {model_size}` (or `python3 download_models.py --all`) "
        "to download model weights locally."
    )


def load_model(
    model_size: str,
    device: str = "cpu",
    compute_type: str = "int8",
    cache_dir: str | Path | None = None,
) -> WhisperModel:
    model_path = resolve_local_model_path(model_size, cache_dir=cache_dir)
    return WhisperModel(
        str(model_path),
        device=device,
        compute_type=compute_type,
        local_files_only=True,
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
