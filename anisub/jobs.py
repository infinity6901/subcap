"""Jobs: one episode each. A job is a folder (data/jobs/<id>/) with job.json (what it is and where it is up to),
cues.json (the subtitles) and audio.wav (the sound, kept so a re-translation does not listen again).

One worker thread does one job at a time, because the speech model uses the whole video card."""
import json, queue, shutil, threading, time, uuid
from pathlib import Path

from . import asr, config, media, names, subs, translate


class Cancelled(Exception):
    pass


_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_q: "queue.Queue[tuple[str, str]]" = queue.Queue()
_cancel: set[str] = set()
_worker: threading.Thread | None = None

# When the AI service is busy or unreachable partway, the job waits and carries on from the line where it stopped.
AUTO_RETRY = [30, 60, 120, 300, 600]            # seconds to wait before each new attempt

STAGES = {"audio": (0.0, 0.05), "listen": (0.05, 0.65), "translate": (0.65, 0.98)}


# ---- storage -----------------------------------------------------------------------------------------------------

def _dir(jid: str) -> Path:
    return config.JOBS / jid


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _save(job: dict) -> None:
    _dir(job["id"]).mkdir(parents=True, exist_ok=True)
    _write(_dir(job["id"]) / "job.json", job)


def load_all() -> None:
    """Read the jobs on disk. A job that was running when the program stopped did not finish: it says so."""
    with _lock:
        _jobs.clear()
        for f in sorted(config.JOBS.glob("*/job.json")) if config.JOBS.exists() else []:
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if j.get("status") in ("queued", "running"):
                j.update(status="error", message="AniSub was closed before this one finished. Run it again.")
            _jobs[j["id"]] = j


def get(jid: str) -> dict | None:
    with _lock:
        j = _jobs.get(jid)
        return dict(j) if j else None


def listing() -> list[dict]:
    with _lock:
        return sorted((dict(j) for j in _jobs.values()), key=lambda j: j["created"], reverse=True)


def cues(jid: str) -> list[dict]:
    try:
        return json.loads((_dir(jid) / "cues.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _publish(jid: str, cu: list[dict]) -> None:
    """Show lines that are not final yet (the page reads them while the job runs). `rev` tells the page something changed."""
    save_cues(jid, cu)
    _bump(jid, pending=_pending(jid, cu))


def _pending(jid: str, cu: list[dict]) -> int:
    """How many lines still have no English (0 when no English was asked for)."""
    with _lock:
        mode = _jobs.get(jid, {}).get("mode", "ja")
    return 0 if mode == "ja" else sum(1 for c in cu if (c.get("ja") or "").strip() and not (c.get("en") or "").strip())


def _bump(jid: str, **fields) -> None:
    with _lock:
        if jid in _jobs:
            _jobs[jid]["rev"] = _jobs[jid].get("rev", 0) + 1
            _jobs[jid].update(fields)


def save_cues(jid: str, new: list[dict]) -> list[dict]:
    clean = []
    for c in new:
        try:
            s, e = float(c["start"]), float(c["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e <= s:
            continue
        clean.append({"start": round(s, 3), "end": round(e, 3), "ja": str(c.get("ja") or "").strip(), "en": str(c.get("en") or "").strip()})
    clean.sort(key=lambda c: (c["start"], c["end"]))
    _write(_dir(jid) / "cues.json", clean)
    return clean


def video_path(job: dict) -> Path | None:
    p = Path(job["source"]) if job.get("source") else None
    return p if p and p.is_file() else None


def delete(jid: str) -> bool:
    with _lock:
        j = _jobs.pop(jid, None)
    if not j:
        return False
    _cancel.add(jid)
    shutil.rmtree(_dir(jid), ignore_errors=True)         # an uploaded video goes with it; a file on disk is never touched
    return True


# ---- running -----------------------------------------------------------------------------------------------------

def create(source: Path, name: str, options: dict, uploaded: bool = False) -> dict:
    mode = options.get("mode", "both")
    if mode not in subs.MODES:
        raise ValueError("mode must be ja, en or both")
    translator = options.get("translator", "ai")
    if translator not in ("ai", "offline"):
        raise ValueError("translator must be ai or offline")
    job = {"id": uuid.uuid4().hex[:10], "name": name, "source": str(source), "uploaded": uploaded, "created": time.time(),
           "status": "queued", "stage": "waiting", "progress": 0.0, "message": "", "mode": mode, "translator": translator,
           "options": {k: options.get(k) for k in ("glossary", "notes", "track", "keep_honorifics", "max_chars", "review") if options.get(k) not in (None, "")},
           "duration": 0.0}
    if uploaded:                                      # the upload moves into the job's folder before anything can read it
        dst = _dir(job["id"]) / ("video" + source.suffix.lower())
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), dst)
        job["source"] = str(dst)
    with _lock:
        _jobs[job["id"]] = job
    _save(job)
    _enqueue(job["id"], "full")
    return dict(job)


def retranslate(jid: str, options: dict) -> dict | None:
    with _lock:
        j = _jobs.get(jid)
        if not j or j["status"] in ("queued", "running"):
            return None
        j["options"] = {**j["options"], **{k: options.get(k) for k in ("glossary", "notes", "keep_honorifics") if options.get(k) not in (None, "")}}
        if options.get("translator") in ("ai", "offline"):
            j["translator"] = options["translator"]
        if options.get("mode") in subs.MODES:
            j["mode"] = options["mode"]
        j.update(status="queued", stage="waiting", progress=0.0, message="")
        snap = dict(j)
    _save(snap)
    _enqueue(jid, "translate")
    return snap


def resume(jid: str) -> dict | None:
    """Carry on translating from the first line that has no English. Only for a job whose listening finished."""
    with _lock:
        j = _jobs.get(jid)
        if not j or j["status"] in ("queued", "running") or not j.get("listened") or j["mode"] == "ja":
            return None
        j.update(status="queued", stage="waiting", progress=0.0, message="")
        snap = dict(j)
    _save(snap)
    _enqueue(jid, "resume")
    return snap


def cancel(jid: str) -> bool:
    j = get(jid)
    if not j or j["status"] not in ("queued", "running"):
        return False
    _cancel.add(jid)
    return True


def _enqueue(jid: str, what: str) -> None:
    global _worker
    _cancel.discard(jid)
    _q.put((jid, what))
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, daemon=True, name="anisub-worker")
            _worker.start()


def _loop() -> None:
    while True:
        try:
            jid, what = _q.get(timeout=2)
        except queue.Empty:
            with _lock:                                   # nothing for a while: let the thread end; _enqueue starts another
                if _q.empty():
                    global _worker
                    _worker = None
                    return
            continue
        if get(jid) is None:
            continue
        try:
            _run(jid, what)
        except Exception as e:                            # last-resort: a job must never kill the worker
            _set(jid, status="error", message=f"Unexpected problem: {e}")


def _set(jid: str, **kw) -> None:
    with _lock:
        j = _jobs.get(jid)
        if not j:
            return
        j.update(kw)
        snap = dict(j)
    if "status" in kw or "stage" in kw or kw.get("progress", 0) in (0.0, 1.0):
        _save(snap)


def _live(jid: str, build, every: float = 1.5):
    """A callback for the speech engine: now and then, turn the lines heard so far into subtitle lines with `build` and
    publish them, so the page shows progress while the model is still working."""
    last = [0.0]

    def on(segs: list[dict]) -> None:
        now = time.monotonic()
        if now - last[0] < every:
            return
        last[0] = now
        _publish(jid, build(asr.clean(segs)))
    return on


def _ja_cues(segs: list[dict], mc: int) -> list[dict]:
    return subs.shape([{"start": s["start"], "end": s["end"], "ja": s["text"], "en": "", "words": s.get("words")} for s in segs], max_chars=mc)


def _en_cues(segs: list[dict]) -> list[dict]:
    return subs.shape([{"start": s["start"], "end": s["end"], "ja": "", "en": s["text"]} for s in segs], max_chars=10 ** 6)


def _reporter(jid: str, stage: str):
    lo, hi = STAGES[stage]
    last = [0.0]

    def report(frac: float, msg: str = "") -> None:
        if jid in _cancel:
            raise Cancelled()
        now = time.monotonic()
        if msg:
            _set(jid, message=msg)
        if now - last[0] > 0.4 or frac >= 0.99:
            last[0] = now
            with _lock:
                if jid in _jobs:
                    _jobs[jid].update(progress=round(lo + (hi - lo) * max(0.0, min(1.0, frac)), 3), stage=stage)
    return report


def _run(jid: str, what: str) -> None:
    job = get(jid)
    _set(jid, status="running", message="")
    d = _dir(jid)
    settings = config.load()
    opts = {**job["options"]}
    opts.setdefault("keep_honorifics", settings["keep_honorifics"])
    try:
        src = video_path(job)
        if src is None:
            raise media.MediaError("The video file is not there any more (was it moved or deleted?).")
        mode, translator = job["mode"], job["translator"]
        existing = cues(jid)
        if what in ("translate", "resume") and any(c.get("ja") for c in existing):
            cu = existing                                   # the listening is done; only the English is (re)done
            if what == "translate":
                for c in cu:
                    c["en"] = ""
        else:
            cu = _listen(jid, src, d, settings, opts, mode, translator)
            _set(jid, listened=True)
            if opts.get("review") and mode != "ja" and translator == "ai" and any(c.get("ja") for c in cu):
                _pause_for_names(jid, cu, settings, opts)       # stop here so the names can be checked before any translating
                return
        if mode != "ja" and any(c.get("ja") for c in cu):
            cu = _translate(jid, cu, d, settings, opts, translator, what)
        save_cues(jid, cu)
        _bump(jid, pending=_pending(jid, cu))
        gaps = _pending(jid, cu)
        note = ""
        if translator == "offline" and mode != "ja" and gaps:
            note = (f"Whisper did not translate {gaps} lines. Press Resume to fill just those with the AI." if config.ai_ready(settings)
                    else f"Whisper did not translate {gaps} lines. Set up an AI in Settings (a local one works) and press Resume to fill just those, or type them in.")
        used = _used_note(get(jid) or job, settings, translator, mode)
        _set(jid, status="done", stage="done", progress=1.0, message=((note + " " if note else "") + (used + "." if used else "")).strip() if cu else "No speech was found in this file.")
    except Cancelled:
        _set(jid, status="cancelled", message="Stopped.")
    except (media.MediaError, translate.TranslateError) as e:
        _set(jid, status="error", message=str(e))
    except ModuleNotFoundError as e:
        _set(jid, status="error", message=f"A part of the program is not installed ({e.name}). Run: pip install -r requirements.txt")
    except Exception as e:
        _set(jid, status="error", message=f"{type(e).__name__}: {e}")


def _used(jid: str, kind: str) -> None:
    """Remember which model really did a pass: the one asked for, or a smaller one when it did not fit the card."""
    last = getattr(asr.engine(), "last", None)
    if last:
        with _lock:
            if jid in _jobs:
                _jobs[jid]["used"] = {**_jobs[jid].get("used", {}), kind: dict(last)}


def _used_note(job: dict, settings: dict, translator: str, mode: str) -> str:
    u, parts = job.get("used") or {}, []
    short = lambda m: str(m).split("/")[-1]

    def part(label: str, e: dict) -> str:
        return f"{label} {short(e['model'])}" + (f" (not {short(e['wanted'])}: it did not fit this video card)" if e["model"] != e["wanted"] else "")
    if u.get("listen"):
        parts.append(part("Listened with", u["listen"]))
    if u.get("english"):
        parts.append(part("English by", u["english"]))
    elif translator == "ai" and mode != "ja":
        parts.append(f"English by {settings.get('ai_model') or 'the AI'}")
    return ". ".join(parts)


def _pause_for_names(jid: str, cu: list[dict], settings: dict, opts: dict) -> None:
    """The Japanese is written. Find the names in it, put a suggested spelling for each into the glossary, and wait: the
    person checks them and presses the button that carries on with the translation."""
    _set(jid, stage="review", message="Finding the names")
    try:
        found = names.suggest(names.find(cu), settings)
    except Exception:
        found = []
    have = opts.get("glossary") or ""
    add = [f"{n['ja']} = {n['en']}" for n in found if n.get("en") and n["ja"] not in have]
    glossary = (have.rstrip() + "\n" if have.strip() else "") + "\n".join(add)
    save_cues(jid, cu)
    with _lock:
        j = _jobs.get(jid)
        if j:
            j["options"] = {**j["options"], "glossary": glossary.strip()}
    _bump(jid, pending=0)
    _set(jid, names=[{**n, "en": n.get("en", "")} for n in found])
    _set(jid, status="review", stage="review", progress=STAGES["translate"][0],
         message="Japanese is ready. Check the names below (the English spelling on the right), fix any, then press Continue.")


def _listen(jid, src, d, settings, opts, mode, translator) -> list[dict]:
    _set(jid, stage="audio", message="Reading the file")
    info = media.probe(src)
    _set(jid, duration=info["duration"])
    wav = d / "audio.wav"
    media.extract_audio(src, wav, media.pick_audio(info, int(opts["track"]) if str(opts.get("track", "")).isdigit() else None))
    report = _reporter(jid, "listen")
    if mode == "en" and translator == "offline":            # Whisper's English alone: one pass, English only
        segs = asr.clean(asr.engine().transcribe(wav, "translate", report, settings, on_segments=_live(jid, _en_cues)))
        _used(jid, "english")
        return _en_cues(segs)
    mc = int(opts.get("max_chars") or settings["max_chars"])
    segs = asr.clean(asr.engine().transcribe(wav, "transcribe", report, settings, on_segments=_live(jid, lambda c: _ja_cues(c, mc))))
    _used(jid, "listen")
    return _ja_cues(segs, mc)


def _wait(jid: str, seconds: float, message: str) -> None:
    """Wait for a while, counting down on the page, and stop at once if the person stops the job."""
    end = time.monotonic() + seconds
    while True:
        left = end - time.monotonic()
        if jid in _cancel:
            raise Cancelled()
        if left <= 0:
            return
        _set(jid, message=message.replace("{t}", f"{int(left) // 60}:{int(left) % 60:02d}"))
        time.sleep(min(1.0, left) if not _NOWAIT else 0)


_NOWAIT = False                                       # tests set this so waiting does not take time


def _translate(jid, cu, d, settings, opts, translator, what: str = "translate") -> list[dict]:
    report = _reporter(jid, "translate")
    if translator == "ai":
        _set(jid, stage="translate", message="Translating")
        try:
            asr.engine().unload()                           # step two gets the whole card: the listening model is let go first
        except Exception:
            pass
        translate.ensure_local_model(settings, report)
        _set(jid, message="Translating")
        o = {"glossary": translate.parse_glossary(opts.get("glossary", "")), "notes": opts.get("notes", ""), "keep_honorifics": opts.get("keep_honorifics", True)}
        _publish(jid, cu)
        for attempt in range(len(AUTO_RETRY) + 1):
            try:
                return translate.translate_ai(cu, settings, o, report, on_batch=lambda c: _publish(jid, c))
            except translate.TranslateError as e:
                _publish(jid, cu)                           # what was translated before it stopped is kept
                if not e.transient or attempt >= len(AUTO_RETRY):
                    if e.transient:
                        e = translate.TranslateError(f"{e} Gave up after {attempt + 1} tries; press Resume to carry on from where it stopped.")
                    raise e
                _wait(jid, AUTO_RETRY[attempt], f"The AI service is busy. Carrying on from line {sum(1 for c in cu if c.get('en')) + 1} "
                                                f"in {{t}} (attempt {attempt + 2} of {len(AUTO_RETRY) + 1})")
        return cu
    saved = d / "english.json"
    def lay(segs):                                      # English heard so far, laid over the Japanese lines by time
        return subs.align_by_time(cu, [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segs])
    segs = None
    if what == "resume" and saved.exists():             # the English was already heard: lay it out again, no need to listen
        try:
            segs = json.loads(saved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            segs = None
    if segs is None:
        _set(jid, stage="translate", message="Listening again for Whisper's English")
        wav = d / "audio.wav"
        if not wav.exists():
            raise media.MediaError("The sound for this episode is gone; run it again from the start.")
        _publish(jid, cu)
        segs = asr.clean(asr.engine().transcribe(wav, "translate", report, settings, on_segments=_live(jid, lay)))
        _used(jid, "english")
        _write(saved, [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in segs])
    cu = lay(segs)
    left = [c for c in cu if (c.get("ja") or "").strip() and not (c.get("en") or "").strip()]
    if left and what == "resume" and config.ai_ready(settings):     # Whisper skipped some lines: the AI does just those
        _publish(jid, cu)
        try:
            asr.engine().unload()
        except Exception:
            pass
        translate.ensure_local_model(settings, report)
        _set(jid, message=f"Filling the {len(left)} lines Whisper skipped with the AI")
        o = {"glossary": translate.parse_glossary(opts.get("glossary", "")), "notes": opts.get("notes", ""), "keep_honorifics": opts.get("keep_honorifics", True)}
        cu = translate.translate_ai(cu, settings, o, report, on_batch=lambda c: _publish(jid, c))
    return cu
