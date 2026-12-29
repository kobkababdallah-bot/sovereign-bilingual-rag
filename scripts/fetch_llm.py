"""Cross-platform (Windows + Linux) idempotent downloader for llama.cpp CPU runtime & Qwen2.5 GGUF.

All binaries (bin/) and GGUF weights (models/) stay local and gitignored.
Sized for CPU-only sovereign deployment (3.87 GB local laptop and ~2.7 GB Streamlit Community Cloud)
with zero external paid APIs at inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

LLAMA_CPP_RELEASE = "b13759"
LLAMA_CPP_WIN_CPU_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    "b13759/llama-b13759-bin-win-cpu-x64.zip"
)
LLAMA_CPP_LINUX_CPU_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    "b13759/llama-b13759-bin-ubuntu-x64.tar.gz"
)


@dataclass(frozen=True)
class LocalLLMSpec:
    alias: str
    hf_repo: str
    filename: str
    license: str
    approx_size_mb: int
    recommended_min_ram_gb: int
    notes: str


LOCAL_LLM_SPECS: dict[str, LocalLLMSpec] = {
    "qwen2.5-0.5b": LocalLLMSpec(
        alias="qwen2.5-0.5b",
        hf_repo="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        license="Apache-2.0",
        approx_size_mb=491,
        recommended_min_ram_gb=3,
        notes="Default for <=4 GB laptops and ~2.7 GB Streamlit Cloud free tier (~1.4-1.6 GB total RSS with e5-small); bilingual AR/EN.",
    ),
    "qwen2.5-1.5b": LocalLLMSpec(
        alias="qwen2.5-1.5b",
        hf_repo="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        license="Apache-2.0",
        approx_size_mb=1117,
        recommended_min_ram_gb=8,
        notes="Stronger Arabic/English instruction following; recommended on >=8 GB RAM CPU hosts.",
    ),
    "qwen2.5-3b": LocalLLMSpec(
        alias="qwen2.5-3b",
        hf_repo="Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        license="Apache-2.0",
        approx_size_mb=1930,
        recommended_min_ram_gb=12,
        notes="Higher quality 3B model; requires >=12 GB RAM or GPU.",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _find_llama_server(bin_dir: Path) -> Path | None:
    if not bin_dir.exists():
        return None
    target = "llama-server.exe" if sys.platform.startswith("win") else "llama-server"
    found = [p for p in bin_dir.rglob(target) if p.is_file()]
    return found[0] if found else None


def ensure_llama_cpp(
    bin_dir: Path = Path("bin/llama"),
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download and extract official prebuilt llama.cpp CPU runtime (Windows or Linux x64)."""
    def notify(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb:
            progress_cb(msg)

    existing = _find_llama_server(bin_dir)
    if existing is not None:
        notify(f"[OK] llama.cpp already present at {existing}")
        return existing

    bin_dir.mkdir(parents=True, exist_ok=True)
    is_win = sys.platform.startswith("win")
    url = LLAMA_CPP_WIN_CPU_URL if is_win else LLAMA_CPP_LINUX_CPU_URL
    archive_name = f"llama-{LLAMA_CPP_RELEASE}-cpu.zip" if is_win else f"llama-{LLAMA_CPP_RELEASE}-cpu.tar.gz"
    archive_path = bin_dir / archive_name

    notify(f"Downloading llama.cpp {LLAMA_CPP_RELEASE} CPU runtime ({'Windows' if is_win else 'Linux x64'})...")
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with archive_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=262144):
                    out.write(chunk)

    notify(f"Extracting {archive_path.name} ({archive_path.stat().st_size / 1e6:.1f} MB)...")
    if is_win:
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(bin_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(bin_dir)
    archive_path.unlink(missing_ok=True)

    server_exe = _find_llama_server(bin_dir)
    if server_exe is None:
        raise FileNotFoundError(f"llama-server binary not found after extracting into {bin_dir}")

    if not is_win:
        for exe_name in ("llama-server", "llama-cli"):
            for p in bin_dir.rglob(exe_name):
                p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    notify(f"[OK] llama.cpp extracted: {server_exe}")
    return server_exe


def ensure_gguf_model(
    alias: str = "qwen2.5-0.5b",
    models_dir: Path = Path("models"),
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Download quantized GGUF weights from Hugging Face via resumable HTTPS streaming."""
    def notify(msg: str) -> None:
        print(msg, flush=True)
        if progress_cb:
            progress_cb(msg)

    if alias not in LOCAL_LLM_SPECS:
        raise ValueError(f"Unknown model alias '{alias}'. Choose from: {list(LOCAL_LLM_SPECS)}")
    spec = LOCAL_LLM_SPECS[alias]
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / spec.filename
    part = models_dir / f"{spec.filename}.part"
    url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/{spec.filename}"

    if dest.exists() and dest.stat().st_size > 100_000_000:
        notify(f"[OK] Model already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    else:
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "sovereign-bilingual-rag/0.3"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            notify(f"Resuming {spec.filename} from {existing / 1e6:.1f} MB...")
        else:
            notify(f"Downloading {spec.hf_repo}/{spec.filename} (~{spec.approx_size_mb} MB)...")

        mode = "ab" if existing > 0 else "wb"
        downloaded = existing
        last_report = existing
        with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 200 and existing > 0:
                    mode = "wb"
                    downloaded = 0
                    last_report = 0
                resp.raise_for_status()
                total_hdr = int(resp.headers.get("content-length", "0"))
                total = (downloaded + total_hdr) if resp.status_code == 206 else total_hdr
                with part.open(mode) as out:
                    for chunk in resp.iter_bytes(chunk_size=262144):
                        out.write(chunk)
                        downloaded += len(chunk)
                        if downloaded - last_report >= 50_000_000:
                            pct = f" ({100.0 * downloaded / total:.0f}%)" if total else ""
                            notify(f"  LLM download progress: {downloaded / 1e6:.0f} MB{pct}")
                            last_report = downloaded
        part.replace(dest)
        notify(f"[OK] Downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")

    manifest = {
        **asdict(spec),
        "source_url": url,
        "downloaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "local_path": str(dest),
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "llama_cpp_release": LLAMA_CPP_RELEASE,
        "llama_cpp_url": LLAMA_CPP_WIN_CPU_URL if sys.platform.startswith("win") else LLAMA_CPP_LINUX_CPU_URL,
    }
    (models_dir / "model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch local llama.cpp binary and quantized Qwen2.5 GGUF.")
    parser.add_argument(
        "--model",
        choices=tuple(LOCAL_LLM_SPECS.keys()),
        default=os.getenv("RAG_LLM_ALIAS", "qwen2.5-0.5b"),
    )
    args = parser.parse_args()
    ensure_llama_cpp()
    ensure_gguf_model(args.model)


if __name__ == "__main__":
    main()
