"""Speech to text with faster-whisper. The model is only loaded when the first episode needs it.

The rest of the program talks to an "engine" with one method, so tests (and other recognisers) can stand in for it:
    engine.transcribe(audio_path, task, progress) -> list of {"start", "end", "text", ...}
"""
import os, re, threading, wave
from pathlib import Path

from . import config

# Japanese-tuned and general models, by the name shown in the page. Sizes are for a video card (int8_float16).
MODEL_CHOICES = {
    "auto": "Automatic (large on a video card, small on the processor)",
    "kotoba-tech/kotoba-whisper-v2.0-faster": "Kotoba Whisper v2 (best for Japanese listening; fits small cards, ~1.5 GB, downloads by itself)",
    "deepdml/faster-whisper-large-v3-turbo-ct2": "Large v3 turbo (accurate, ~1.6 GB)",
    "large-v3": "Large v3 (most accurate, ~3 GB; steps down to Medium if the card is too small)",
    "medium": "Medium (~1.5 GB)",
    "small": "Small (fast, ~0.5 GB)",
}

# Phrases Whisper makes up over silence or music; they are only dropped when the model was also unsure.
_PHANTOM = re.compile(r"^(ご視聴ありがとうございました|ご視聴ありがとうございます|チャンネル登録(よろしく|お願い)(お願い)?します?|おやすみなさい|字幕[:：].*|ありがとうございました)[。！!\s]*$")


def read_wav(path: Path):
    """The 16 kHz mono wav AniSub itself made, as the float array the model takes. Doing this here, instead of handing
    the model a file name, keeps AniSub independent of the audio decoder inside faster-whisper (its newest PyAV broke it)."""
    import numpy as np
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError("expected 16-bit mono audio")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


# Models for Whisper's own English ("translate" task). Not every Whisper can: the turbo, distilled (distil-*, Kotoba) and
# English-only (*.en) ones were trained without it, so they would give Japanese or nonsense.
TRANSLATE_CHOICES = {
    "auto": "Automatic (Medium on a video card, Small on the processor)",
    "medium": "Medium (~1.5 GB, a good balance)",
    "large-v3": "Large v3 (best, ~3 GB; steps down to Medium if the card is too small)",
    "large-v2": "Large v2 (~3 GB, often steadier than v3 for translation)",
    "small": "Small (fast, rougher, ~0.5 GB)",
    "base": "Base (very fast, rough)",
}


def can_translate(model: str) -> bool:
    m = (model or "").lower()
    return not ("turbo" in m or "distil" in m or "kotoba" in m or m.endswith(".en") or "-en" in m.rsplit("/", 1)[-1])


def speech_regions(audio) -> list[tuple[float, float]]:
    """Where there is a voice, from the Silero detector that ships inside faster-whisper (it runs on the processor, a few
    seconds per hour of sound). Used to pull each line's start and end in to the sound that was really spoken."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        got = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=250, speech_pad_ms=80))
        return [(g["start"] / 16000.0, g["end"] / 16000.0) for g in got]
    except Exception:
        return []                                       # no detector: the lines keep Whisper's own times


def snap(seg: dict, regions: list[tuple[float, float]], slack: float = 0.15) -> dict:
    """Pull a line's start up to the first voice inside it and its end back to the last: Whisper starts lines a little
    early and lets them run over the silence or music that follows. A line with no voice found in it is left alone."""
    inside = [(s, e) for s, e in regions if e > seg["start"] + 0.05 and s < seg["end"] - 0.05]
    if not inside:
        return seg
    start, end = max(seg["start"], inside[0][0] - slack), min(seg["end"], inside[-1][1] + slack)
    return {**seg, "start": start, "end": end} if end - start >= 0.2 else seg


# When a model does not fit in the video card's memory, the next smaller one is used instead (all of these can translate,
# except the two Japanese-tuned ones, whose step down can listen but is only used for listening).
SMALLER = {"large-v3": "medium", "large-v2": "medium", "medium": "small",
           "kotoba-tech/kotoba-whisper-v2.0-faster": "small", "deepdml/faster-whisper-large-v3-turbo-ct2": "small"}


def out_of_memory(e: BaseException) -> bool:
    return isinstance(e, MemoryError) or "out of memory" in str(e).lower() or "failed to allocate" in str(e).lower()


class Engine:
    def __init__(self):
        self._model = None
        self._key = None
        self.last: dict | None = None                 # which model really did the last pass (it may have stepped down)
        self._too_big: set[str] = set()                # models that did not fit this card; skipped from then on
        self._lock = threading.Lock()

    @staticmethod
    def pick(settings: dict, task: str = "transcribe") -> tuple[str, str, str]:
        """(model, device, compute type) from the settings and what this computer has. The turbo and Kotoba models were
        not trained to translate, so for Whisper's own English they give way to one that was."""
        dev = settings.get("device", "auto")
        if dev == "auto":
            try:
                import ctranslate2
                dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                dev = "cpu"
        if task == "translate":                             # its own model: the one for listening may be unable to translate
            model = (settings.get("offline_model") or "").strip() or "auto"
            if model == "auto":
                own = (settings.get("asr_model") or "").strip() or "auto"
                model = own if own != "auto" and can_translate(own) else ("medium" if dev == "cuda" else "small")
        else:
            model = (settings.get("asr_model") or "").strip() or "auto"
            if model == "auto":
                model = "deepdml/faster-whisper-large-v3-turbo-ct2" if dev == "cuda" else "small"
        return model, dev, ("int8_float16" if dev == "cuda" else "int8")

    def unload(self) -> None:
        """Let go of the speech model, so the video card's memory is free for the translation model that comes next."""
        with self._lock:
            self._model, self._key = None, None
        import gc; gc.collect()

    def _fit(self, model: str, dev: str) -> str:
        """The wanted model, or the next smaller one when it is known not to fit the video card."""
        while dev == "cuda" and model in self._too_big and model in SMALLER:
            model = SMALLER[model]
        return model

    def _load(self, settings: dict, progress, task: str = "transcribe"):
        model, dev, compute = self.pick(settings, task)
        model = self._fit(model, dev)
        if self._key == (model, dev):
            return self._model
        from faster_whisper import WhisperModel          # imported late: the page works without it installed
        if self._model is not None:                      # let go of the other model first: a 4 GB card cannot hold two
            self._model, self._key = None, None
            import gc; gc.collect()
        config.MODELS.mkdir(parents=True, exist_ok=True)
        while True:
            progress(0.0, f"Loading the speech model ({model}) — the first time it is downloaded")
            try:
                self._model = WhisperModel(model, device=dev, compute_type=compute, download_root=str(config.MODELS))
                break
            except Exception as e:
                if dev != "cuda":
                    raise
                if out_of_memory(e) and model in SMALLER:       # too big for this card: step down, not give up
                    self._too_big.add(model)
                    model = SMALLER[model]
                    progress(0.0, f"That model does not fit the video card's memory; using {model} instead")
                    continue
                progress(0.0, "The video card could not be used; trying the processor")
                model, dev, compute = ("small" if settings.get("asr_model", "auto") == "auto" else model), "cpu", "int8"
        self._key = (model, dev)
        return self._model

    def transcribe(self, audio: Path, task: str = "transcribe", progress=lambda f, msg="": None, settings: dict | None = None,
                   on_segments=None) -> list[dict]:
        """on_segments(list so far) is called after each line is heard, so the page can show them as they come."""
        settings = settings or config.load()
        with self._lock:
            samples = read_wav(Path(audio))
            regions = speech_regions(samples)
            wanted = self.pick(settings, task)[0]
            while True:
                model = self._load(settings, progress, task)
                try:
                    out = self._run(model, samples, regions, task, progress, on_segments)
                    self.last = {"model": self._key[0] if self._key else wanted, "wanted": wanted, "device": self._key[1] if self._key else ""}
                    return out
                except Exception as e:
                    shrink = SMALLER.get(self._key[0]) if self._key and self._key[1] == "cuda" else None
                    if not (out_of_memory(e) and shrink):
                        raise                                     # not a memory problem (or nothing smaller): a real error
                    self._too_big.add(self._key[0])               # ran out part-way: drop it and start this pass again smaller
                    self._model, self._key = None, None
                    import gc; gc.collect()
                    progress(0.0, f"The video card ran out of memory; starting again with {shrink}")

    def _run(self, model, samples, regions, task, progress, on_segments) -> list[dict]:
        if True:  # (body kept at this depth)
            words = bool(os.environ.get("ANISUB_WORD_TIMES"))      # word times are exact but crash the engine on some NVIDIA set-ups
            segments, info = model.transcribe(
                samples, language="ja", task=task, beam_size=5, vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 200},
                condition_on_previous_text=False,         # stops one bad line from repeating for the whole episode
                word_timestamps=words, **({"hallucination_silence_threshold": 2.0} if words else {}),
                temperature=(0.0, 0.2, 0.4))
            total = max(float(getattr(info, "duration", 0) or 0), 1.0)
            out = []
            for s in segments:
                seg = snap({"start": float(s.start), "end": float(s.end)}, regions)
                out.append({"start": seg["start"], "end": seg["end"], "text": s.text.strip(),
                            "logprob": getattr(s, "avg_logprob", 0.0), "no_speech": getattr(s, "no_speech_prob", 0.0),
                            "compression": getattr(s, "compression_ratio", 1.0),
                            "words": [(float(w.start), float(w.end), w.word) for w in (getattr(s, "words", None) or [])]})
                progress(min(0.99, float(s.end) / total), "")
                if on_segments:
                    on_segments(out)
            return out


def tighten(seg: dict, max_word: float = 1.2, base: float = 1.0, per_char: float = 0.4) -> dict:
    """Whisper's line boundaries are loose: a line often starts a little early and runs on over the silence, music or the
    next sound effect (a 8-character line shown for 10 seconds is typical). The times of the first and last WORD are
    much better. Words stretched over silence are shortened, and a line is never longer than people can speak its text."""
    seg = dict(seg)
    if "start" not in seg or "end" not in seg:
        return seg
    words = [list(w) for w in seg.get("words") or [] if w[1] >= w[0]]
    for w in words:                                    # one word held for seconds is Whisper filling a gap
        if w[1] - w[0] > max_word:
            w[1] = w[0] + max(0.25, 0.2 * len(w[2].strip()))
    if words:
        if words[-1][1] > words[0][0]:
            seg["start"], seg["end"] = words[0][0], words[-1][1]
    chars = len((seg.get("text") or "").strip())
    if seg["end"] - seg["start"] > base + per_char * chars:
        seg["end"] = seg["start"] + base + per_char * chars
    seg["words"] = [tuple(w) for w in words]
    return seg


def clean(segments: list[dict]) -> list[dict]:
    """Drop what Whisper invents: lines it was unsure about that are made-up sign-offs, loops of the same line,
    and text that is mostly repeated characters."""
    out, run = [], 0
    for s in segments:
        text = (s.get("text") or "").strip()
        if not text:
            continue
        unsure = s.get("logprob", 0.0) < -0.9 or s.get("no_speech", 0.0) > 0.6
        if unsure and _PHANTOM.match(text):
            continue
        if s.get("compression", 1.0) > 2.4 and unsure:
            continue
        if re.fullmatch(r"(.)\1{7,}", text):
            continue
        if out and text == out[-1]["text"]:
            run += 1
            if run >= 2:                                   # the same line a third time in a row is a loop
                continue
        else:
            run = 0
        out.append(tighten({**s, "text": text}))
    return out


_engine = Engine()
_current = _engine


def engine():
    return _current


def set_engine(e):
    """Tests put a stand-in here; None puts the real one back."""
    global _current
    _current = e or _engine
