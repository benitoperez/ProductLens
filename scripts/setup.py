"""One-shot environment check + model download.

    python scripts/setup.py            # verify deps, download HF models, pull the Ollama model
    python scripts/setup.py --check    # verify only, download nothing

Run inside the project virtual environment (see README for creating it).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def ok(msg):
    print(f"  [ok] {msg}")


def warn(msg):
    print(f"  [!!] {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    print("Python")
    v = sys.version_info
    (ok if (3, 11) <= (v.major, v.minor) <= (3, 12) else warn)(f"Python {v.major}.{v.minor}.{v.micro} (3.11/3.12 tested)")

    print("Packages")
    from src.instrumentation import dependency_versions, hardware_info

    for name, ver in dependency_versions().items():
        (ok if ver else warn)(f"{name} {ver or 'MISSING: pip install -r requirements.txt'}")

    print("Hardware")
    for k, val in hardware_info().items():
        ok(f"{k}: {val}")

    from src import config as C

    print("Specialized models (Hugging Face, public, no account needed)")
    from src.instrumentation import hf_model_size_mb

    for mid in (C.SENTIMENT_MODEL, C.EMBEDDING_MODEL):
        size = hf_model_size_mb(mid)
        if size:
            ok(f"{mid} cached ({size} MB)")
        elif args.check:
            warn(f"{mid} not cached (downloads automatically on first run)")
        else:
            from huggingface_hub import snapshot_download

            snapshot_download(mid)
            ok(f"{mid} downloaded")

    print("Local LLM (Ollama)")
    from src.models.local_llm import OllamaLLM

    llm = OllamaLLM()
    up, why = llm.available()
    if up:
        ok(f"{C.OLLAMA_MODEL} ready: {llm.model_info()}")
    elif shutil.which("ollama") and not args.check:
        print(f"  pulling {C.OLLAMA_MODEL} ...")
        subprocess.run(["ollama", "pull", C.OLLAMA_MODEL], check=False)
        up, why = llm.available()
        (ok if up else warn)(why if not up else f"{C.OLLAMA_MODEL} ready")
    else:
        warn(f"{why}. Install Ollama from https://ollama.com/download (Windows: winget install Ollama.Ollama), "
             f"then: ollama pull {C.OLLAMA_MODEL}")

    print("Hosted LLM (Anthropic)")
    import os

    (ok if os.getenv("ANTHROPIC_API_KEY") else warn)(
        "ANTHROPIC_API_KEY set" if os.getenv("ANTHROPIC_API_KEY") else
        "ANTHROPIC_API_KEY not set: copy .env.example to .env and add your key (optional; Pipeline C only)")
    print("\nNext: python scripts/collect_reviews.py  ->  streamlit run app.py")


if __name__ == "__main__":
    main()
