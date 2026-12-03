# Whisper Speech to Text

A local speech-to-text engine with a Streamlit web UI. Audio is transcribed on your own machine with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (OpenAI Whisper weights running on the CTranslate2 inference engine). No transcription API, account, or cloud service is required.

The app accepts uploaded audio files or a browser microphone recording, shows the transcript and timing metadata, and exports plain text or SubRip subtitles.

## Features

- File upload for `wav`, `mp3`, `m4a`, `flac`, `ogg`, `webm`, and `mp4`.
- Browser microphone recording via `st.audio_input` (produces WAV).
- Six Whisper model choices: `tiny`, `base`, `small`, `medium`, `large-v3`, `turbo`.
- CPU-first defaults (`int8` quantization) so the app runs without a GPU.
- Optional CUDA execution with `float16`, `int8_float16`, `int8`, or `float32`.
- Language auto-detection plus a shortcut list of 18 common languages.
- `transcribe` and `translate` (to English) tasks.
- Silence filtering with Silero VAD, configurable beam size.
- In-app audio preview, detected language, audio duration, segment count, and processing time.
- Downloadable `.txt` transcript and `.srt` subtitle file with `HH:MM:SS,mmm` timestamps.
- Whisper model is cached between runs by Streamlit; changing model/device/compute type reloads it.

## Project layout

```text
whisper-streamlit/
├── app.py              # Streamlit UI: widgets, cached model, results, downloads
├── transcribe.py       # Local-first model loading, transcription, dataclasses, output formatters
├── download_models.py  # Standalone stdlib + curl downloader for populating model_cache/
├── model_cache/        # Local, symlink-free CTranslate2 model directories (gitignored)
├── requirements.txt    # Pinned top-level dependencies
├── .gitignore          # Ignores the venv, model_cache, caches, secrets, and loose audio files
├── data/               # Small speech samples for manual and automated testing
└── .venv/              # Local virtual environment (created by the setup commands)
```

`app.py` calls the small API in `transcribe.py`:

- `load_model(model_size, device, compute_type, cache_dir)` loads a local CTranslate2 directory from `model_cache/<model_size>/` (or `WHISPER_CACHE_DIR`) with `local_files_only=True` and returns a `faster_whisper.WhisperModel`.
- `available_local_models(cache_dir)` returns which `MODEL_SIZES` are currently installed in `model_cache/`.
- `transcribe_audio(model, audio_bytes, ...)` writes the bytes to a temporary file with the correct suffix, runs `model.transcribe(...)`, consumes the segment generator, removes the temp file, and returns an immutable `Transcript`.
- `format_txt(transcript)` and `format_srt(transcript)` produce the downloadable files.

## Requirements

- Python 3.12 or newer. This project was created and verified with Python 3.13.18.
- `python3 -m venv` support and pip.
- Enough free disk space for the packages and the Whisper weights. Approximate CTranslate2 model sizes after download: `tiny` ~75 MB, `base` ~150 MB, `small` ~500 MB, `medium` ~1.5 GB, `large-v3`/`turbo` ~1.5-3 GB depending on quantization.
- A CPU is sufficient. An NVIDIA GPU with CUDA 12 and cuDNN 9 is optional (see [GPU setup](#gpu-setup-optional)).
- Microphone input requires the browser to grant microphone permission; use `localhost` or HTTPS.

## Installation

From this directory:

```bash
cd /home/kvemuru/whisper-streamlit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

To refresh an existing environment after a requirements change:

```bash
python -m pip install -r requirements.txt
```

For a fully reproducible environment, optionally record the resolved versions:

```bash
python -m pip freeze > requirements.lock.txt
```

### Download models locally (`model_cache/`)

The app runs **strictly local-first** and loads models from `./model_cache/<size>/` with zero network calls at runtime. Populate `model_cache/` once using the standalone downloader (which uses Python's standard library + system `curl`, so OS-trusted enterprise/proxy certificates such as Zscaler work automatically):

```bash
# Download all 6 Whisper model variants (~7.0 GB total)
python3 download_models.py --all

# Or download only specific variants
python3 download_models.py tiny small

# Check local installation status and disk usage
python3 download_models.py --list
```

Approximate disk space per model in `model_cache/`:

| Model | Repo | Approximate size |
| --- | --- | --- |
| `tiny` | `Systran/faster-whisper-tiny` | ~78 MB |
| `base` | `Systran/faster-whisper-base` | ~148 MB |
| `small` | `Systran/faster-whisper-small` | ~487 MB |
| `medium` | `Systran/faster-whisper-medium` | ~1.53 GB |
| `turbo` | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | ~1.62 GB |
| `large-v3` | `Systran/faster-whisper-large-v3` | ~3.09 GB |
| **Total (all 6)** | | **~7.0 GB** |

Because each model folder contains flat, symlink-free files (`config.json`, `model.bin`, `tokenizer.json`, `vocabulary.*`, and `preprocessor_config.json` where applicable), `model_cache/` can be copied directly across machines for offline use.

### Why `av` is pinned to 18.1.0

`faster-whisper` 1.2.1 calls `av.open(..., metadata_errors="ignore")`. `av` 19.x removed that keyword, which causes `TypeError: open() got an unexpected keyword argument 'metadata_errors'` at transcription time. Keep `av==18.1.0` until `faster-whisper` is updated.

## Running the app

```bash
cd /home/kvemuru/whisper-streamlit
source .venv/bin/activate
streamlit run app.py
```

Streamlit prints a local URL (normally <http://localhost:8501>). Open it in a browser; a non-headless browser window is not required.

Useful variants:

```bash
streamlit run app.py --server.port 8501
streamlit run app.py --server.headless true --server.port 8599
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

The third form exposes the UI on all interfaces. Only use it on a trusted network; the app has no authentication. For remote access, prefer an SSH tunnel:

```bash
ssh -L 8501:127.0.0.1:8501 user@host
```

A headless smoke check:

```bash
curl http://127.0.0.1:8599/_stcore/health
```

A healthy server returns `200`.

## Using the UI

1. Pick an audio source in the main panel: **Upload a file** or **Record with microphone**.
2. Provide audio. The selected file is previewed in the player.
3. Adjust the sidebar settings:
   - **Model**: larger is usually more accurate but slower and uses more memory.
   - **Device**: `cpu` (default) or `cuda` if you configured GPU support.
   - **Compute type**: `int8` is the CPU default; `float16` is the CUDA default.
   - **Language**: `Auto-detect` by default; force a language for better accuracy on known audio.
   - **Task**: `transcribe` keeps the original language; `translate` outputs English. Select a model other than `turbo` for translation.
   - **Filter silence (VAD)**: on by default; removes non-speech sections.
   - **Word-level timestamps**: passed to the backend for alignment; the current UI renders segment-level timestamps only.
   - **Beam size**: 1 is fastest, 5 is balanced, higher values can improve difficult audio at the cost of speed.
4. Click **Transcribe**. The selected model loads directly from `model_cache/` and is cached in memory for subsequent runs.
5. Read the transcript, metrics, and **Timestamped segments** expander; download `.txt` or `.srt`.

To use a different model later, change the sidebar selection and transcribe again; Streamlit will load and cache the new model.

## Sample audio

The `data/` directory contains four small speech clips from the `faster-whisper` test fixtures (MIT-licensed repository). They are tracked despite the global audio-file ignore rules in `.gitignore`.

| File | Duration | Good for |
| --- | --- | --- |
| `data/jfk.flac` | 11 s | Short English speech; the quickest end-to-end smoke test. |
| `data/hotwords.mp3` | 4 s | Very short clip for latency checks. |
| `data/stereo_diarization.wav` | 5 s | Stereo audio decoding check. |
| `data/multilingual.mp3` | 60 s | Longer clip for VAD, timestamps, and subtitle downloads. |

Upload any of these with **Model** set to `tiny` to get a fast first result. With `jfk.flac` and English forced, `tiny` produces:

```text
And so my fellow Americans ask not what your country can do for you ask what you can do for your country.
```

The same files can be passed directly to `transcribe_audio()` as shown in [Programmatic use and smoke test](#programmatic-use-and-smoke-test).

## Configuration

Defaults can be preset with environment variables before starting Streamlit:

| Variable | Default | Meaning |
| --- | --- | --- |
| `WHISPER_MODEL` | `small` | Initial model selection in the sidebar. |
| `WHISPER_DEVICE` | `cpu` | Initial device (`cpu` or `cuda`). |
| `WHISPER_COMPUTE_TYPE` | `int8` on CPU, `float16` on CUDA | Initial compute type. |
| `WHISPER_CACHE_DIR` | `./model_cache` | Directory containing local `<model_size>/` CTranslate2 model folders. |
| `HF_TOKEN` | unset | Optional Hugging Face token used by `download_models.py` for higher rate limits. |

Example:

```bash
export WHISPER_MODEL=base
export WHISPER_DEVICE=cpu
export WHISPER_COMPUTE_TYPE=int8
export WHISPER_CACHE_DIR=/home/kvemuru/whisper-streamlit/.model-cache
streamlit run app.py
```

Environment variables must be exported in the shell that launches Streamlit. A `.env` file is ignored by `.gitignore` and is **not** loaded automatically because `python-dotenv` is not a dependency. The sidebar selections override these defaults for the current session.

## Choosing a model

| Model | Notes |
| --- | --- |
| `tiny` | Fastest and smallest; useful for smoke tests and very low-resource machines. Lowest accuracy. |
| `base` | Good speed/accuracy compromise for short CPU recordings. |
| `small` | Default; noticeably better accuracy than `base`, still practical on CPU with `int8`. |
| `medium` | Higher accuracy, substantially slower on CPU. |
| `large-v3` | Highest general accuracy; typically needs a GPU for comfortable latency. |
| `turbo` | Distilled large-v3 variant optimized for speed; strong for English, faster than `large-v3`. |

For CPU use, keep `int8` and start with `base` or `small`. Set beam size to 1 for quick experiments and 5 for final transcripts. Long files need more RAM; `int8` roughly halves model memory compared with `float32`.

## GPU setup (optional)

`faster-whisper` needs CUDA 12 cuBLAS and cuDNN 9 for GPU execution. With an NVIDIA driver already installed:

```bash
source .venv/bin/activate
python -m pip install nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'
export LD_LIBRARY_PATH="$(python -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))'):$LD_LIBRARY_PATH"
streamlit run app.py
```

Then select `cuda` and `float16` (or `int8_float16` to reduce VRAM) in the sidebar. The machine this project was created on has no `nvidia-smi`, so the tested configuration is CPU + `int8`.

For CUDA 11 / cuDNN 8, the upstream `faster-whisper` documentation recommends downgrading to `ctranslate2==3.24.0`; that also requires relaxing the pin in `requirements.txt`.

## Programmatic use and smoke test

The transcription layer can be used without Streamlit:

```bash
curl -L -o /tmp/jfk.flac https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/tests/data/jfk.flac
source .venv/bin/activate
python - <<'PY'
from transcribe import format_srt, load_model, transcribe_audio

model = load_model("tiny", device="cpu", compute_type="int8")
with open("/tmp/jfk.flac", "rb") as handle:
    audio = handle.read()
result = transcribe_audio(model, audio, suffix=".flac", language="en")
print(result.language, result.duration, len(result.segments))
print(result.text)
print(format_srt(result))
PY
```

Expected output begins:

```text
en 11.0 1
And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

## Verification performed

- `python -m pip install -r requirements.txt` completed and `python -m pip check` reported no broken requirements.
- `python -m compileall -q app.py transcribe.py` passed.
- The JFK speech sample above transcribed correctly with `tiny` / CPU `int8`, and a `word_timestamps=True` run completed.
- `streamlit run app.py --server.headless true --server.port 8599` returned `200` from `/_stcore/health`.

## Troubleshooting

| Symptom | Likely fix |
| --- | --- |
| `Model '<size>' is not installed in local cache` | Run `python3 download_models.py <size>` (or `--all`) to populate `model_cache/`. |
| SSL / corporate proxy errors (e.g. Zscaler) when downloading models | Use `python3 download_models.py --all`; it delegates HTTP transfers to system `curl`, which uses the OS certificate store instead of Python's `certifi` bundle. |
| `TypeError: open() got an unexpected keyword argument 'metadata_errors'` | `av` 19.x is installed; reinstall `av==18.1.0`. |
| Hugging Face rate-limit or unauthenticated warnings | Set `HF_TOKEN` in the environment before launching Streamlit. |
| Very slow transcription or high RAM use on CPU | Use `tiny`/`base`, keep `int8`, lower beam size, and process shorter clips. |
| No microphone option or recording fails | Grant browser microphone permission and use `localhost` or HTTPS. |
| CUDA initialization errors | Verify CUDA 12/cuDNN 9 libraries, set `LD_LIBRARY_PATH`, then select a CUDA compute type. CUDA 11 needs `ctranslate2==3.24.0`. |
| Empty transcript | Confirm the file contains speech, try forcing the language, lower VAD aggressiveness by disabling it, or raise beam size. |
| Weights re-download repeatedly | Set `WHISPER_CACHE_DIR` to a persistent directory and reuse it. |
| Unsupported audio container | Convert the file to WAV/MP3/FLAC; PyAV handles decoding, but the suffix must match the real format. |

## Limitations

- Transcription is file-based, not live streaming; processing starts when **Transcribe** is clicked.
- The UI displays segment-level timing; word-level timestamps are computed by the backend but not rendered.
- There is no built-in authentication, upload size limit, or request queue; this is a local/single-user tool.
- Speaker diarization, punctuation restoration models, and fine-tuning are not included.

## Dependency versions

| Package | Version | Purpose |
| --- | --- | --- |
| `streamlit` | 1.67.0 | Web UI, widgets, caching, downloads. |
| `faster-whisper` | 1.2.1 | Whisper transcription API on CTranslate2. |
| `ctranslate2` | 4.9.0 | Optimized inference runtime; pulls in CUDA-capable wheels when needed. |
| `av` | 18.1.0 | Audio decoding; pinned for compatibility with `faster-whisper` 1.2.1. |
| `huggingface-hub` | 1.33.0 | Model weight downloads and cache handling. |
| `numpy` | 2.5.5 | Numeric compatibility pin (also bounded by Streamlit to `<3`). |

Transitive dependencies such as `onnxruntime` (used by the VAD filter), `tokenizers`, `pandas`, `pyarrow`, and `altair` are installed automatically by pip.
