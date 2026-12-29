"""Reproducible downloader for local llama.cpp CPU runtime and quantized Qwen2.5 GGUF models.

All binaries (bin/) and GGUF weights (models/) stay local and gitignored.
Sized for CPU-only sovereign deployment with zero external paid APIs at inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

LLAMA_CPP_RELEASE = "b13759"
LLAMA_CPP_WIN_CPU_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/"
    "b13759/llama-b13759-bin-win-cpu-x64.zip"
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
        recommended_min_ram_gb=4,
        notes="Default for <=4 GB RAM CPU-only laptops (i7-7500U, 3.87 GB total / ~0.94 GB free RAM); bilingual AR/EN.",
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
        notes="Higher quality 3B model; requires >=12 GB RAM or GPU (deferred on 3.87 GB host).",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ensure_llama_cpp(bin_dir: Path = Path("bin/llama")) -> Path:
    """Download and extract official prebuilt llama.cpp Windows x64 CPU binaries."""
    server_exe = bin_dir / "llama-server.exe"
    cli_exe = bin_dir / "llama-cli.exe"
    if server_exe.exists() and cli_exe.exists():
        print(f"[OK] llama.cpp already present at {bin_dir}", flush=True)
        return server_exe

    bin_dir.mkdir(parents=True, exist_ok=True)
    zip_path = bin_dir / f"llama-{LLAMA_CPP_RELEASE}-win-cpu-x64.zip"
    print(f"Downloading llama.cpp {LLAMA_CPP_RELEASE} CPU runtime...", flush=True)
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        with client.stream("GET", LLAMA_CPP_WIN_CPU_URL) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as out:
                for chunk in resp.iter_bytes(chunk_size=262144):
                    out.write(chunk)
    print(f"Extracting {zip_path.name} ({zip_path.stat().st_size / 1e6:.1f} MB)...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(bin_dir)
    zip_path.unlink(missing_ok=True)

    # Handle nested folder if zip created one
    if not server_exe.exists():
        found = list(bin_dir.rglob("llama-server.exe"))
        if found:
            return found[0]
        raise FileNotFoundError(f"llama-server.exe not found after extracting into {bin_dir}")
    print(f"[OK] llama.cpp extracted to {bin_dir}", flush=True)
    return server_exe


def ensure_gguf_model(alias: str = "qwen2.5-0.5b", models_dir: Path = Path("models")) -> Path:
    """Download quantized GGUF weights from Hugging Face via resumable HTTPS streaming."""
    if alias not in LOCAL_LLM_SPECS:
        raise ValueError(f"Unknown model alias '{alias}'. Choose from: {list(LOCAL_LLM_SPECS)}")
    spec = LOCAL_LLM_SPECS[alias]
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / spec.filename
    part = models_dir / f"{spec.filename}.part"
    url = f"https://huggingface.co/{spec.hf_repo}/resolve/main/{spec.filename}"

    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"[OK] Model already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "sovereign-bilingual-rag/0.3"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            print(f"Resuming {spec.filename} from {existing / 1e6:.1f} MB...", flush=True)
        else:
            print(f"Downloading {url} (~{spec.approx_size_mb} MB)...", flush=True)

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
                        if downloaded - last_report >= 25_000_000:
                            pct = f" ({100.0 * downloaded / total:.0f}%)" if total else ""
                            print(f"  progress: {downloaded / 1e6:.1f} MB{pct}", flush=True)
                            last_report = downloaded
        part.replace(dest)
        print(f"[OK] Downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)

    manifest = {
        **asdict(spec),
        "source_url": url,
        "downloaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "local_path": str(dest),
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "llama_cpp_release": LLAMA_CPP_RELEASE,
        "llama_cpp_url": LLAMA_CPP_WIN_CPU_URL,
    }
    (models_dir / "model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Manifest saved: models/model_manifest.json | sha256={manifest['sha256'][:16]}...", flush=True)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch local llama.cpp binary and quantized Qwen2.5 GGUF.")
    parser.add_argument("--model", choices=tuple(LOCAL_LLM_SPECS.keys()), default="qwen2.5-0.5b")
    args = parser.parse_args()
    ensure_llama_cpp()
    ensure_gguf_model(args.model)


if __name__ == "__main__":
    main()
