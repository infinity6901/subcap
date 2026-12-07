"""The real engine's own code, with faster-whisper's model replaced by a stand-in (the real one needs a download)."""
import types, sys
from pathlib import Path
from anisub import asr


def wav(path, seconds=1):
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x10" * 16000 * seconds)
    return path


class Seg:
    def __init__(self, s, e, t): self.start, self.end, self.text, self.avg_logprob, self.no_speech_prob, self.compression_ratio = s, e, t, -0.2, 0.0, 1.0


def install(monkeypatch, fail_cuda=False):
    made = []
    class M:
        def __init__(self, name, device, compute_type, download_root):
            if fail_cuda and device == "cuda":
                raise RuntimeError("CUDA out of memory")
            made.append((name, device, compute_type)); self.kw = None
        def transcribe(self, audio, **kw):
            import numpy as np
            assert isinstance(audio, np.ndarray) and audio.dtype == np.float32 and len(audio) == 16000      # the samples, not a file name
            made.append(kw)
            return iter([Seg(0, 2, " こんにちは "), Seg(2, 10, "なに")]), types.SimpleNamespace(duration=10)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=M))
    return made


def test_engine_loads_once_asks_for_japanese_with_the_safe_settings_and_reports_progress(monkeypatch, tmp_path):
    made = install(monkeypatch)
    e, seen = asr.Engine(), []
    a = wav(tmp_path / "a.wav")
    out = e.transcribe(a, "transcribe", lambda f, m="": seen.append(f), {"device": "cpu", "asr_model": "small"})
    out2 = e.transcribe(a, "translate", lambda f, m="": None, {"device": "cpu", "asr_model": "small"})
    assert [m for m in made if isinstance(m, tuple)] == [("small", "cpu", "int8")]            # loaded once, kept
    kw = [m for m in made if isinstance(m, dict)]
    assert kw[0]["language"] == "ja" and kw[0]["word_timestamps"] is False and kw[0]["vad_filter"] and kw[0]["condition_on_previous_text"] is False and kw[1]["task"] == "translate"
    assert [s["text"] for s in out] == ["こんにちは", "なに"] and seen[-2:] == [0.2, 0.99] and len(out2) == 2


def test_a_video_card_that_cannot_load_the_model_falls_back_to_the_processor(monkeypatch, tmp_path):
    made = install(monkeypatch, fail_cuda=True)
    msgs = []
    asr.Engine().transcribe(wav(tmp_path / "a.wav"), "transcribe", lambda f, m="": msgs.append(m), {"device": "cuda", "asr_model": "auto"})
    assert [m for m in made if isinstance(m, tuple)] == [("small", "cpu", "int8")] and any("processor" in m for m in msgs)


def test_wav_reader_gives_floats_and_refuses_other_formats(tmp_path):
    import wave
    a = asr.read_wav(wav(tmp_path / "a.wav"))
    assert abs(float(a[0]) - 0x1000 / 32768) < 1e-6
    with wave.open(str(tmp_path / "s.wav"), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0" * 8)
    import pytest
    with pytest.raises(ValueError):
        asr.read_wav(tmp_path / "s.wav")


def test_snap_pulls_a_line_in_to_the_voice_inside_it():
    regions = [(6.0, 6.8), (7.0, 8.0), (20.0, 21.0)]
    s = asr.snap({"start": 4.34, "end": 14.82}, regions)
    assert (round(s["start"], 2), round(s["end"], 2)) == (5.85, 8.15)         # the long tail over silence is cut, a little slack kept
    assert asr.snap({"start": 30, "end": 31}, regions) == {"start": 30, "end": 31}        # no voice found: left alone
    assert asr.snap({"start": 0, "end": 10}, []) == {"start": 0, "end": 10}
    keep = asr.snap({"start": 6.5, "end": 6.9}, [(6.0, 6.8)])
    assert keep["start"] == 6.5 and keep["end"] == 6.9                        # never widens a line


def test_the_detector_finds_nothing_in_silence_and_never_raises(tmp_path):
    import numpy as np
    assert asr.speech_regions(np.zeros(16000 * 2, dtype=np.float32)) == []
    assert asr.speech_regions("not audio") == []


def test_switching_models_lets_go_of_the_first_one(monkeypatch, tmp_path):
    made, alive = [], []
    class M:
        def __init__(self, name, device, compute_type, download_root):
            made.append(name); alive.append(name); self.name = name
        def __del__(self): alive.remove(self.name)
        def transcribe(self, audio, **kw): return iter([]), types.SimpleNamespace(duration=1)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=M))
    e, a = asr.Engine(), wav(tmp_path / "a.wav")
    s = {"device": "cuda", "asr_model": "deepdml/faster-whisper-large-v3-turbo-ct2", "offline_model": "medium"}
    e.transcribe(a, "transcribe", settings=s); e.transcribe(a, "translate", settings=s); e.transcribe(a, "translate", settings=s)
    assert made == ["deepdml/faster-whisper-large-v3-turbo-ct2", "medium"] and alive == ["medium"]      # one in memory at a time, and no reload


def test_a_model_too_big_for_the_card_steps_down(tmp_path, monkeypatch):
    import sys, types
    tried = []

    class Model:
        def __init__(self, name, **kw):
            tried.append(name)
            if name in ("large-v3",):
                raise RuntimeError("CUDA failed with error out of memory")

        def transcribe(self, *a, **k):
            return iter([types.SimpleNamespace(start=0.0, end=1.0, text="x")]), types.SimpleNamespace(duration=1.0)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    msgs = []
    e = asr.Engine()
    out = e.transcribe(wav(tmp_path / "a.wav"), "translate", lambda f, m="": msgs.append(m), {"device": "cuda", "offline_model": "large-v3"})
    assert tried == ["large-v3", "medium"] and out[0]["text"] == "x" and any("does not fit" in m for m in msgs)
    e.transcribe(wav(tmp_path / "a.wav"), "translate", lambda f, m="": None, {"device": "cuda", "offline_model": "large-v3"})
    assert tried == ["large-v3", "medium"]             # remembered: not tried again


def test_running_out_of_memory_part_way_restarts_smaller(tmp_path, monkeypatch):
    import sys, types
    tried = []

    class Model:
        def __init__(self, name, **kw):
            self.name = name; tried.append(name)

        def transcribe(self, *a, **k):
            def gen():
                if self.name == "large-v3":
                    raise RuntimeError("CUDA out of memory")
                yield types.SimpleNamespace(start=0.0, end=1.0, text="ok")
            return gen(), types.SimpleNamespace(duration=1.0)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    out = asr.Engine().transcribe(wav(tmp_path / "a.wav"), "translate", lambda f, m="": None, {"device": "cuda", "offline_model": "large-v3"})
    assert tried == ["large-v3", "medium"] and out[0]["text"] == "ok"


def test_unload_lets_go_of_the_model(tmp_path, monkeypatch):
    e = asr.Engine(); e._model, e._key = object(), ("medium", "cuda")
    e.unload()
    assert e._model is None and e._key is None
