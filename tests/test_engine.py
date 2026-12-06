"""The real engine's own code, with faster-whisper's model replaced by a stand-in (the real one needs a download)."""
import types, sys
from pathlib import Path
from anisub import asr


class Seg:
    def __init__(self, s, e, t): self.start, self.end, self.text, self.avg_logprob, self.no_speech_prob, self.compression_ratio = s, e, t, -0.2, 0.0, 1.0


def install(monkeypatch, fail_cuda=False):
    made = []
    class M:
        def __init__(self, name, device, compute_type, download_root):
            if fail_cuda and device == "cuda":
                raise RuntimeError("CUDA out of memory")
            made.append((name, device, compute_type)); self.kw = None
        def transcribe(self, path, **kw):
            made.append(kw)
            return iter([Seg(0, 2, " こんにちは "), Seg(2, 10, "なに")]), types.SimpleNamespace(duration=10)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=M))
    return made


def test_engine_loads_once_asks_for_japanese_with_the_safe_settings_and_reports_progress(monkeypatch, tmp_path):
    made = install(monkeypatch)
    e, seen = asr.Engine(), []
    out = e.transcribe(tmp_path / "a.wav", "transcribe", lambda f, m="": seen.append(f), {"device": "cpu", "asr_model": "small"})
    out2 = e.transcribe(tmp_path / "a.wav", "translate", lambda f, m="": None, {"device": "cpu", "asr_model": "small"})
    assert [m for m in made if isinstance(m, tuple)] == [("small", "cpu", "int8")]            # loaded once, kept
    kw = [m for m in made if isinstance(m, dict)]
    assert kw[0]["language"] == "ja" and kw[0]["vad_filter"] and kw[0]["condition_on_previous_text"] is False and kw[1]["task"] == "translate"
    assert [s["text"] for s in out] == ["こんにちは", "なに"] and seen[-2:] == [0.2, 0.99] and len(out2) == 2


def test_a_video_card_that_cannot_load_the_model_falls_back_to_the_processor(monkeypatch, tmp_path):
    made = install(monkeypatch, fail_cuda=True)
    msgs = []
    asr.Engine().transcribe(tmp_path / "a.wav", "transcribe", lambda f, m="": msgs.append(m), {"device": "cuda", "asr_model": "auto"})
    assert [m for m in made if isinstance(m, tuple)] == [("small", "cpu", "int8")] and any("processor" in m for m in msgs)
