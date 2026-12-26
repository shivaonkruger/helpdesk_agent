"""Build-time model download, baked into the image.

Deliberately standalone (only depends on app/config.py), so editing application code does not
invalidate this ~800 MB Docker layer. Keep model names/URLs in sync with rag.py, guardrails.py
and voice.py.
"""
import os
import urllib.request
from pathlib import Path

from app.config import settings

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_FILES = [os.environ.get("KOKORO_MODEL_FILE", "kokoro-v1.0.onnx"), "voices-v1.0.bin"]


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def main() -> None:
    print(f"[models] embeddings: {settings.embed_model}", flush=True)
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(settings.embed_model, device="cpu")

    # Gated Prompt Guard 2 is fetched at runtime only when HF_TOKEN is provided.
    print(f"[models] injection classifier: {settings.injection_fallback_model}", flush=True)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    AutoTokenizer.from_pretrained(settings.injection_fallback_model)
    AutoModelForSequenceClassification.from_pretrained(settings.injection_fallback_model)

    print(f"[models] whisper: {settings.whisper_model}", flush=True)
    from faster_whisper import WhisperModel

    WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")

    print("[models] kokoro tts", flush=True)
    for name in KOKORO_FILES:
        _fetch(f"{KOKORO_RELEASE}/{name}", Path(settings.models_dir) / name)
    print("[models] done", flush=True)


if __name__ == "__main__":
    main()
