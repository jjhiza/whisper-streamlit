#!/usr/bin/env python3
"""Download CTranslate2 Whisper models into a portable local model_cache/ directory.

Uses only the Python standard library and system `curl` so enterprise TLS
proxies (such as Zscaler, trusted in the OS certificate store) work out of the
box without modifying Python virtual environments.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "model_cache"

MODEL_REPOS: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

ALLOW_PATTERNS = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)

REQUIRED_MODEL_FILES = ("config.json", "model.bin", "tokenizer.json")


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    configured = cache_dir or os.getenv("WHISPER_CACHE_DIR")
    return Path(configured).expanduser() if configured else DEFAULT_CACHE_DIR


def is_valid_model_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not all((path / name).is_file() for name in REQUIRED_MODEL_FILES):
        return False
    return any(p.is_file() for p in path.glob("vocabulary.*"))


def format_bytes(num_bytes: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _hf_endpoint() -> str:
    return (os.getenv("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def _curl_auth_config() -> str | None:
    token = os.getenv("HF_TOKEN")
    if not token:
        return None
    escaped = token.replace("\\", "\\\\").replace('"', '\\"')
    return f'header = "Authorization: Bearer {escaped}"\n'


def _require_curl() -> str:
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError(
            "`curl` was not found on PATH. Install curl to download models."
        )
    return curl


def list_repo_files(repo_id: str, revision: str = "main") -> list[tuple[str, int | None]]:
    curl = _require_curl()
    endpoint = _hf_endpoint()
    url = f"{endpoint}/api/models/{repo_id}/tree/{quote(revision, safe='')}"
    cmd = [curl, "-fsSL", "--retry", "3", "--retry-delay", "2"]
    auth_config = _curl_auth_config()
    if auth_config is not None:
        cmd.extend(["-K", "-"])
    cmd.append(url)

    result = subprocess.run(
        cmd,
        input=auth_config,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"Failed to query {url}: {stderr}")

    entries = json.loads(result.stdout)
    matched: list[tuple[str, int | None]] = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        path = entry.get("path", "")
        if "/" in path:
            continue
        if not any(fnmatch.fnmatch(path, pattern) for pattern in ALLOW_PATTERNS):
            continue
        lfs = entry.get("lfs")
        size = (
            lfs.get("size")
            if isinstance(lfs, dict) and lfs.get("size") is not None
            else entry.get("size")
        )
        matched.append((path, int(size) if size is not None else None))

    matched.sort(key=lambda item: item[0])
    if not matched:
        raise RuntimeError(f"No Whisper model files found in {repo_id}@{revision}")
    return matched


def download_file(
    repo_id: str,
    filename: str,
    dest: Path,
    expected_size: int | None = None,
    revision: str = "main",
) -> None:
    if dest.is_file() and expected_size is not None and dest.stat().st_size == expected_size:
        print(f"  [skip] {filename} ({format_bytes(expected_size)})")
        return

    curl = _require_curl()
    endpoint = _hf_endpoint()
    url = (
        f"{endpoint}/{repo_id}/resolve/{quote(revision, safe='')}/"
        f"{quote(filename, safe='/')}"
    )
    part_path = dest.with_name(f"{dest.name}.part")

    # If an existing partial file is larger than expected, restart cleanly.
    if (
        part_path.is_file()
        and expected_size is not None
        and part_path.stat().st_size > expected_size
    ):
        part_path.unlink()

    size_label = f" ({format_bytes(expected_size)})" if expected_size is not None else ""
    print(f"  [get]  {filename}{size_label}", flush=True)

    cmd = [
        curl,
        "-fSL",
        "-C",
        "-",
        "--retry",
        "3",
        "--retry-delay",
        "2",
    ]
    if sys.stderr.isatty():
        cmd.append("--progress-bar")
    else:
        cmd.append("-sS")

    auth_config = _curl_auth_config()
    if auth_config is not None:
        cmd.extend(["-K", "-"])
    cmd.extend(["-o", str(part_path), url])

    result = subprocess.run(
        cmd,
        input=auth_config,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"curl failed for {url} with exit code {result.returncode}"
        )

    actual_size = part_path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Size mismatch for {filename}: expected {expected_size} bytes, got {actual_size}"
        )

    os.replace(part_path, dest)


def download_model(model_size: str, cache_dir: Path, revision: str = "main") -> Path:
    repo_id = MODEL_REPOS[model_size]
    target_dir = cache_dir / model_size
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==> {model_size} ({repo_id}) -> {target_dir}", flush=True)
    files = list_repo_files(repo_id, revision=revision)
    for filename, expected_size in files:
        download_file(
            repo_id,
            filename,
            target_dir / filename,
            expected_size=expected_size,
            revision=revision,
        )

    if not is_valid_model_dir(target_dir):
        raise RuntimeError(
            f"Downloaded directory {target_dir} is missing required files: {REQUIRED_MODEL_FILES}"
        )
    return target_dir


def print_status(cache_dir: Path) -> None:
    print(f"Local model cache: {cache_dir}")
    total_bytes = 0
    for model_size in MODEL_REPOS:
        model_dir = cache_dir / model_size
        if is_valid_model_dir(model_dir):
            size_bytes = sum(
                p.stat().st_size for p in model_dir.iterdir() if p.is_file()
            )
            total_bytes += size_bytes
            status = f"installed ({format_bytes(size_bytes)})"
        else:
            status = "missing"
        print(f"  {model_size:<10} {status}")
    print(f"Total installed size: {format_bytes(total_bytes)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download CTranslate2 Whisper models into local model_cache/."
    )
    parser.add_argument(
        "models",
        nargs="*",
        choices=tuple(MODEL_REPOS),
        metavar="MODEL",
        help=f"Model size(s) to download: {', '.join(MODEL_REPOS)}",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all 6 Whisper model variants (~7.0 GB total).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Show local installation status and disk usage.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"Target cache directory (default: WHISPER_CACHE_DIR or {DEFAULT_CACHE_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cache_dir = resolve_cache_dir(args.cache_dir)

    if args.list:
        print_status(cache_dir)
        return 0

    selected = list(MODEL_REPOS) if args.all else list(dict.fromkeys(args.models))
    if not selected:
        parser.print_help()
        return 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    for model_size in selected:
        download_model(model_size, cache_dir)

    print()
    print_status(cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
