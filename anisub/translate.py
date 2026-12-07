"""Japanese to English, two ways.

* AI: any service that speaks the OpenAI chat format (Gemini, OpenAI, OpenRouter, a local server). Lines go in small
  batches with the lines just before them and a list of names, so characters keep the same name and the tone carries on.
* Offline: Whisper's own "translate to English" pass, laid over the Japanese cues by time (see subs.align_by_time).
"""
import json, re, time, urllib.error, urllib.request

from . import config


class TranslateError(Exception):
    """Something the person can fix (a wrong key, no connection); the message says what. `transient` means "the service
    is busy or unreachable": trying again later can work, so the job waits and resumes by itself."""

    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


class _Pacer:
    """Keeps requests to the AI service at a polite pace: at most `rpm` a minute, and slower still for a while after the
    service has said it is overloaded (each "slow down" doubles the gap, up to 8 times; each success eases it back)."""

    def __init__(self):
        self.last, self.factor = 0.0, 1.0

    def wait(self, rpm: float) -> None:
        gap = 60.0 / max(1.0, float(rpm or 12)) * self.factor
        delay = self.last + gap - _now()
        if delay > 0 and not _FAST:
            _sleep(delay)
        self.last = _now()

    def throttled(self) -> None:
        self.factor = min(8.0, self.factor * 2)

    def ok(self) -> None:
        self.factor = max(1.0, self.factor * 0.8)


_now, _sleep = time.monotonic, time.sleep       # tests replace these
pacer = _Pacer()


SYSTEM = """You are a professional anime subtitle translator (Japanese to English).
Rules:
- Translate each numbered line into natural, concise English that fits on a subtitle (about 42 characters per line is ideal, never more than two lines).
- Keep the speaker's tone: casual, polite, rough, cute. Keep sentence-final interjections short.
- Use the glossary exactly for names and terms. Keep every character's name spelled the same way throughout.
- {honorifics}
- Lines come in order from one episode; earlier lines are given as context only. Translate ONLY the numbered lines.
- Never merge or drop lines. If a line is just a sound or a name, translate it as such ("Hm?", "Ah!").
- Do not add notes, quotes or explanations.
Reply with ONLY a JSON array: [{{"i": <number>, "en": "<translation>"}}, ...] with one entry per numbered line."""


def _system(opts: dict) -> str:
    honor = ("Keep Japanese honorifics (-san, -kun, -chan, -sama, -senpai, -sensei) attached to names." if opts.get("keep_honorifics", True)
             else "Drop Japanese honorifics; use natural English forms of address instead.")
    s = SYSTEM.format(honorifics=honor)
    if opts.get("notes"):
        s += "\n\nAbout this episode (use it to resolve who is who and what is meant):\n" + str(opts["notes"]).strip()[:2000]
    if opts.get("glossary"):
        s += "\n\nGlossary (Japanese = English):\n" + str(opts["glossary"]).strip()[:3000]
    return s


def _chat(settings: dict, system: str, user: str, timeout: float = 120.0, tries: int = 4) -> str:
    local = config.is_local(settings.get("base_url"))
    if local:                                           # a model on this computer has no quota; it only needs time
        timeout = max(timeout, 900.0)
    else:
        pacer.wait(settings.get("ai_rpm", 12))
    base = (settings.get("base_url") or "").rstrip("/")
    if not base or not config.ai_ready(settings):
        raise TranslateError("No AI service is set up. Open Settings and add a key, or choose the offline translation.")
    body = json.dumps({"model": settings.get("ai_model"), "temperature": 0.3,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(base + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + settings["api_key"]} if settings.get("api_key") else {})})
    last = ""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            pacer.ok()
            return data["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code in (401, 403):
                raise TranslateError(f"The AI service refused the key (HTTP {e.code}). Check it in Settings. {detail}")
            if e.code == 404:
                raise TranslateError(f"The AI service does not know the address or model ({settings.get('base_url')}, {settings.get('ai_model')}). {detail}")
            if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                raise TranslateError(f"The AI service said HTTP {e.code}: {detail}")
            if e.code == 429 and re.search(r"per ?day|daily|PerDay", detail):
                raise TranslateError("The AI service says today's free allowance is used up. Resume later (or tomorrow), or choose another model in Settings. " + detail[:160])
            if e.code == 429:
                pacer.throttled()
            wait = e.headers.get("Retry-After") if e.headers else None
            last = f"HTTP {e.code}"
            delay = min(120.0, float(wait)) if wait and wait.replace(".", "", 1).isdigit() else min(60.0, 4.0 * (2 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last, delay = str(getattr(e, "reason", e)), min(30.0, 4.0 * (2 ** attempt))
        except (KeyError, IndexError, ValueError):
            last, delay = "an answer in an unexpected shape", 1.0
        if attempt + 1 < tries:
            time.sleep(delay if not _FAST else 0)
    raise TranslateError(f"The AI service is busy or could not be reached ({last}).", transient=True)


_FAST = False          # tests set this so a retry does not wait


def _parse(text: str) -> dict[int, str]:
    """Pull {number: english} out of a reply, even when it is wrapped in a code fence or has chatter around it."""
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return {}
    try:
        arr = json.loads(text[start:end + 1])
    except ValueError:
        return {}
    out = {}
    for item in arr if isinstance(arr, list) else []:
        if isinstance(item, dict) and "i" in item:
            try:
                out[int(item["i"])] = str(item.get("en", item.get("t", ""))).strip()
            except (TypeError, ValueError):
                pass
    return out


def translate_ai(cues: list[dict], settings: dict, opts: dict | None = None, progress=lambda f, msg="": None,
                 batch: int | None = None, context: int = 6, on_batch=lambda cues: None, only_missing: bool = True) -> list[dict]:
    """Fill each cue's "en". Lines that already have English are skipped (that is how a stopped job carries on from where it
    was); lines that cannot be translated stay empty (and show in Japanese on export). Few, large requests: `batch` lines
    each, at the pace in settings (ai_rpm)."""
    opts = {**{"keep_honorifics": settings.get("keep_honorifics", True)}, **(opts or {})}
    batch = batch or int(settings.get("ai_batch", 40))
    system = _system(opts)
    todo = [i for i, c in enumerate(cues) if (c.get("ja") or "").strip() and not (only_missing and (c.get("en") or "").strip())]
    total = max(1, len(todo))
    done = 0
    for rnd in range(3):                                # round 1: everything; rounds 2 and 3: only what the service skipped
        ids_all = todo if rnd == 0 else [i for i in todo if not cues[i].get("en")]
        for s in range(0, len(ids_all), batch):
            ids = ids_all[s:s + batch]
            before = [i for i in range(ids[0] - 1, -1, -1) if cues[i].get("en")][:context][::-1]
            ctx = "".join(f"{cues[i]['ja']} => {cues[i]['en']}\n" for i in before)
            got = _ask(settings, system, cues, ids, ctx)
            for i in ids:
                if got.get(i):
                    cues[i]["en"] = got[i]
            done = sum(1 for i in todo if cues[i].get("en"))
            progress(done / total, "")
            on_batch(cues)                              # the page shows each batch, and it is saved, as soon as it is translated
        if all(cues[i].get("en") for i in todo):
            break
    return cues


def _ask(settings, system, cues, ids, ctx) -> dict[int, str]:
    lines = "\n".join(f"{i}: {cues[i]['ja']}" for i in ids)
    user = (f"Earlier lines, for context only (Japanese => English):\n{ctx}\n" if ctx else "") + f"Translate these lines:\n{lines}"
    got = _parse(_chat(settings, system, user))
    return {i: got[i] for i in ids if i in got and got[i]}


def ensure_local_model(settings: dict, progress=lambda f, msg="": None) -> None:
    """With Ollama as the AI service, make sure the chosen model is on this computer, and download it if it is not
    (a few GB, once). Does nothing for any other service."""
    if settings.get("provider") != "ollama":
        return
    root = (settings.get("base_url") or "").rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    name = (settings.get("ai_model") or "").strip()
    if not name:
        raise TranslateError("Choose a model in Settings (for example translategemma:4b).")
    try:
        with urllib.request.urlopen(root + "/api/tags", timeout=10) as r:
            have = {m.get("name", "") for m in json.load(r).get("models", [])}
    except (urllib.error.URLError, OSError, ValueError):
        raise TranslateError("Ollama is not running. Install it from ollama.com, start it, and run this again.")
    if name in have or (":" not in name and name + ":latest" in have):
        return
    progress(0.0, f"Downloading {name} (once)…")
    req = urllib.request.Request(root + "/api/pull", data=json.dumps({"model": name, "stream": True}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                if ev.get("error"):
                    raise TranslateError(f"Ollama could not download {name}: {ev['error']}")
                if ev.get("total"):
                    pct = int(100 * ev.get("completed", 0) / ev["total"])
                    progress(0.0, f"Downloading {name}… {pct}%")
    except (urllib.error.URLError, OSError) as e:
        raise TranslateError(f"Downloading {name} failed: {getattr(e, 'reason', e)}")


def parse_glossary(text: str) -> str:
    """Keep only 'ja = en' lines (a person may paste with blank lines and comments)."""
    return "\n".join(l.strip() for l in (text or "").splitlines() if re.search(r"\S\s*[=＝:：]\s*\S", l) and not l.lstrip().startswith("#"))
