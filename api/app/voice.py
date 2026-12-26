"""Speech-to-text and text-to-speech.

Public API:
    download() -> None
        Build time: fetch faster-whisper (settings.whisper_model) and the Kokoro onnx model +
        voices file into settings.models_dir.
    transcribe(audio: bytes, filename: str = "audio.webm") -> str
        Accepts browser MediaRecorder output (webm/opus; also wav/mp3/ogg). English. Returns text.
    synthesize(text: str) -> bytes | None
        Returns WAV bytes spoken with settings.tts_voice, or None if TTS is unavailable
        (the browser then falls back to speechSynthesis). Must never raise.

STT: faster-whisper (CTranslate2, CPU int8). Audio is decoded through PyAV, so webm/opus from
MediaRecorder works without a system ffmpeg.
TTS: Kokoro-82M via kokoro-onnx (onnxruntime, CPU). The fp32 model (310 MB) is the default because
on CPU it measured ~20% faster than the int8 one (88 MB); set KOKORO_MODEL_FILE=kokoro-v1.0.int8.onnx
for a smaller image. Phonemization uses the espeak-ng library bundled by the `espeakng-loader`
wheel, so no apt package is needed.

Heavy imports are done lazily so `from app import voice` stays fast.
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import urllib.request
from pathlib import Path

from app.config import settings

log = logging.getLogger(__name__)

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
# kokoro-v1.0.onnx (fp32, 310 MB) | kokoro-v1.0.int8.onnx (88 MB, slower on CPU) | kokoro-v1.0.fp16.onnx
KOKORO_MODEL_FILE = os.environ.get("KOKORO_MODEL_FILE", "kokoro-v1.0.onnx")
KOKORO_VOICES_FILE = "voices-v1.0.bin"
# CPU synthesis runs at roughly real time (~600 chars = ~25 s of speech), so keep spoken answers short.
TTS_MAX_CHARS = int(os.environ.get("TTS_MAX_CHARS", "300"))

_lock = threading.Lock()
_whisper = None
_kokoro = None
_kokoro_failed = False


# --------------------------------------------------------------------------- download
def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[voice] {dest.name} already present", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[voice] downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def download() -> None:
    _get_whisper()  # instantiating caches the CTranslate2 model under HF_HOME
    models = Path(settings.models_dir)
    _fetch(f"{KOKORO_RELEASE}/{KOKORO_MODEL_FILE}", models / KOKORO_MODEL_FILE)
    _fetch(f"{KOKORO_RELEASE}/{KOKORO_VOICES_FILE}", models / KOKORO_VOICES_FILE)
    # Warm up once so a broken TTS install fails loudly at build time.
    if synthesize("Hello.") is None:
        print("[voice] WARNING: Kokoro TTS warm-up failed; browser TTS will be used", flush=True)


# --------------------------------------------------------------------------- models
def _get_whisper():
    global _whisper
    if _whisper is None:
        with _lock:
            if _whisper is None:
                from faster_whisper import WhisperModel

                _whisper = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    return _whisper


def _get_kokoro():
    global _kokoro, _kokoro_failed
    if _kokoro is None and not _kokoro_failed:
        with _lock:
            if _kokoro is None and not _kokoro_failed:
                try:
                    from kokoro_onnx import Kokoro

                    models = Path(settings.models_dir)
                    _kokoro = Kokoro(str(models / KOKORO_MODEL_FILE), str(models / KOKORO_VOICES_FILE))
                except Exception:
                    log.exception("Kokoro TTS unavailable")
                    _kokoro_failed = True
    return _kokoro


# --------------------------------------------------------------------------- STT
MAX_AUDIO_SECONDS = int(os.environ.get("MAX_AUDIO_SECONDS", "60"))


class AudioTooLong(ValueError):
    """Raised before decoding/transcribing a clip longer than MAX_AUDIO_SECONDS."""


def transcribe(audio: bytes, filename: str = "audio.webm") -> str:
    suffix = Path(filename or "").suffix.lower() or ".webm"
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
        suffix = ".webm"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(audio)
        segments, info = _get_whisper().transcribe(
            path, language="en", vad_filter=True, beam_size=1
        )
        # `segments` is lazy: check the clip length before spending CPU on decoding it.
        if info.duration and info.duration > MAX_AUDIO_SECONDS:
            raise AudioTooLong(f"Please keep voice questions under {MAX_AUDIO_SECONDS} seconds.")
        text = " ".join(s.text.strip() for s in segments).strip()
        # Whisper writes spoken employee IDs as "E-102" / "E 102"; the tools expect "E102".
        return re.sub(r"\b([Ee])[-\s]?(\d{3,5})\b", lambda m: "E" + m.group(2), text)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# --------------------------------------------------------------------------- TTS
_TAG_RE = re.compile(r"\[REDACTED_([A-Z_]+)\]")
_CITATION_BRACKET_RE = re.compile(r"\[[^\[\]]*(?:\.md|\.txt|\.pdf|§)[^\[\]]*\]", re.I)
_CITATION_PAREN_RE = re.compile(r"\((?:\s*(?:source|sources|see)\s*:)[^()]*\)", re.I)
_SOURCE_LINE_RE = re.compile(r"^\s*(?:sources?|references?)\s*:.*$", re.I | re.M)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]*\)")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s)\]>]+[^\s.,;:!?)\]>]", re.I)


def clean_for_speech(text: str) -> str:
    """Turn a markdown chat answer into something pleasant to listen to."""
    if not text:
        return ""
    t = text
    # Redaction tags -> spoken words ("[REDACTED_EMAIL]" -> "redacted email")
    t = _TAG_RE.sub(lambda m: " redacted " + m.group(1).replace("_", " ").lower() + " ", t)
    # Citations
    t = _CITATION_BRACKET_RE.sub("", t)
    t = _CITATION_PAREN_RE.sub("", t)
    t = _SOURCE_LINE_RE.sub("", t)
    # Links / URLs
    t = _MD_LINK_RE.sub(r"\1 (the link in the chat)", t)
    t = _URL_RE.sub("the link in the chat", t)
    # Code
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = t.replace("`", "")
    # Headings, bullets, quotes, numbered lists
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*>\s?", "", t, flags=re.M)
    t = re.sub(r"^\s*[-*+\u2022]\s+", "", t, flags=re.M)
    t = re.sub(r"^\s*(\d+)[.)]\s+", r"\1. ", t, flags=re.M)
    # Emphasis
    t = re.sub(r"\*\*|__", "", t)
    t = re.sub(r"(?<!\w)[*_](?=\S)(.+?)(?<=\S)[*_](?!\w)", r"\1", t)
    t = t.replace("*", "").replace("#", "")
    # Tables / separators
    t = t.replace("|", ", ")
    t = re.sub(r"^\s*[-=_]{3,}\s*$", "", t, flags=re.M)
    # Line breaks -> sentence breaks
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    t = " ".join(ln if ln[-1] in ".!?:;," else ln + "." for ln in lines)
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    t = re.sub(r"([.,;:!?])\1+", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return _truncate(t, TTS_MAX_CHARS)


def _truncate(t: str, limit: int) -> str:
    if len(t) <= limit:
        return t
    head = t[:limit]
    cut = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    if cut >= limit // 3:
        return head[: cut + 1]
    cut = head.rfind(" ")
    return (head[:cut] if cut > 0 else head).rstrip(",;: ") + "."


def synthesize(text: str) -> bytes | None:
    try:
        spoken = clean_for_speech(text)
        if not spoken or not re.search(r"\w", spoken):
            return None
        kokoro = _get_kokoro()
        if kokoro is None:
            return None
        import io

        import soundfile as sf

        samples, sample_rate = kokoro.create(spoken, voice=settings.tts_voice, speed=1.0, lang="en-us")
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()
    except Exception:
        log.exception("TTS synthesis failed")
        return None
