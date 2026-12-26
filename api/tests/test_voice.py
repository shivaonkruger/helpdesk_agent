"""Voice round-trip tests (needs the models from voice.download(); ffmpeg only for the webm test)."""
import io
import shutil
import subprocess
import time

import pytest

from app import voice


def _is_wav(b: bytes) -> bool:
    return b[:4] == b"RIFF" and b[8:12] == b"WAVE"


@pytest.fixture(scope="module")
def question_wav() -> bytes:
    voice.synthesize("Warm up.")  # load the model outside the timing
    t0 = time.perf_counter()
    wav = voice.synthesize("How many leave days does E102 have left?")
    print(f"\n[timing] synthesize: {time.perf_counter() - t0:.2f}s")
    assert wav is not None and _is_wav(wav)
    return wav


def test_wav_is_valid(question_wav):
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(question_wav))
    assert sr == 24000
    assert 1.0 < len(data) / sr < 10.0


def test_roundtrip_wav(question_wav):
    voice.transcribe(question_wav, "warm.wav")  # load the model outside the timing
    t0 = time.perf_counter()
    text = voice.transcribe(question_wav, "q.wav")
    print(f"\n[timing] transcribe (wav): {time.perf_counter() - t0:.2f}s -> {text!r}")
    low = text.lower()
    assert "leave" in low and "days" in low
    assert "e102" in low.replace(" ", "")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_roundtrip_webm(question_wav, tmp_path):
    src = tmp_path / "q.wav"
    dst = tmp_path / "q.webm"
    src.write_bytes(question_wav)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:a", "libopus", "-b:a", "32k", str(dst)],
        check=True,
    )
    t0 = time.perf_counter()
    text = voice.transcribe(dst.read_bytes(), "question.webm")
    print(f"\n[timing] transcribe (webm): {time.perf_counter() - t0:.2f}s -> {text!r}")
    low = text.lower()
    assert "leave" in low and "days" in low
    assert "e102" in low.replace(" ", "")


def test_clean_strips_markdown_and_citations():
    raw = (
        "## Annual leave\n"
        "- You get **20 days** per year [leave_policy.md § Annual Leave].\n"
        "* Carry over up to `5` days (source: leave_policy.md).\n"
        "Apply at https://hr.acme.example/leave or email [REDACTED_EMAIL].\n"
        "Sources: leave_policy.md"
    )
    out = voice.clean_for_speech(raw)
    print(f"\n[clean] {out!r}")
    for bad in ("**", "#", "`", "[", "]", "§", ".md", "source", "http", "- ", "* "):
        assert bad not in out, bad
    assert "20 days" in out
    assert "the link in the chat" in out
    assert "redacted email" in out


def test_clean_truncates_at_sentence():
    long = " ".join(f"This is sentence number {i}." for i in range(100))
    out = voice.clean_for_speech(long)
    assert len(out) <= voice.TTS_MAX_CHARS
    assert out.endswith(".")


@pytest.mark.parametrize("text", ["", "   ", "**", "[leave_policy.md § Annual Leave]"])
def test_synthesize_empty_never_raises(text):
    out = voice.synthesize(text)
    assert out is None or (_is_wav(out) and len(out) < 200_000)
