"""Japanese to English, two ways.

* AI: any service that speaks the OpenAI chat format (Gemini, OpenAI, OpenRouter, a local server). Lines go in small
  batches with the lines just before them and a list of names, so characters keep the same name and the tone carries on.
* Offline: Whisper's own "translate to English" pass, laid over the Japanese cues by time (see subs.align_by_time).
"""
import json, re, time, urllib.error, urllib.request

from . import config, glossary, tags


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
- Translate each line marked [TRANSLATE_X] into natural, concise English that fits on a subtitle (about 42 characters per line is ideal, never more than two lines).
- Keep the speaker's tone: casual, polite, rough, cute. Keep sentence-final interjections short.
- Keep every character's name spelled the same way throughout. Use the glossary, when there is one, exactly.
- {honorifics}
- Lines come in order from one episode. Lines marked [CONTEXT] and the earlier lines are for understanding only: never translate them.
- NEVER merge lines: when one sentence runs over several marked lines, translate each line's part under its own number. Never skip a number.
- If a line is just a sound or a name, translate it as such ("Hm?", "Ah!").
- Do not add notes, quotes or explanations.
Reply with ONLY [TRANSLATE_X]translation[/TRANSLATE_X] for every marked line, keeping each line's number (X)."""


def _system(opts: dict, terms: list[tuple[str, str]] | None = None, strict: list[tuple[str, str]] | None = None) -> str:
    honor = ("Keep Japanese honorifics (-san, -kun, -chan, -sama, -senpai, -sensei) attached to names." if opts.get("keep_honorifics", True)
             else "Drop Japanese honorifics; use natural English forms of address instead.")
    s = SYSTEM.format(honorifics=honor)
    if opts.get("notes"):
        s += "\n\nAbout this episode (use it to resolve who is who and what is meant):\n" + str(opts["notes"]).strip()[:2000]
    if terms:
        s += "\n\nGlossary (Japanese = English), only the entries that occur in this request:\n" + glossary.block(terms)[:3000]
    if strict:
        s += "\n\nSTRICT: the previous answer did not use these spellings. Use exactly:\n" + glossary.block(strict)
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


LOCAL_BATCH = 10         # small local models merge and renumber lines in big batches
AFTER = 6                # following lines sent as context, so a sentence that runs over is understood


def style_of(settings: dict) -> str:
    """"gemma": TranslateGemma's own one-line prompt; "chat": numbered batches. "auto" picks by the model's name."""
    st = (settings.get("ai_style") or "auto").lower()
    if st in ("chat", "gemma"):
        return st
    return "gemma" if "translategemma" in (settings.get("ai_model") or "").lower() else "chat"


def effective_batch(settings: dict, batch: int | None = None) -> int:
    n = int(batch or settings.get("ai_batch", 40))
    return min(n, LOCAL_BATCH) if config.is_local(settings.get("base_url")) else n


def translate_ai(cues: list[dict], settings: dict, opts: dict | None = None, progress=lambda f, msg="": None,
                 batch: int | None = None, context: int = 6, on_batch=lambda cues: None, only_missing: bool = True) -> list[dict]:
    """Fill each cue's "en". Lines that already have English are skipped (that is how a stopped job carries on from where it
    was); lines that cannot be translated stay empty (and show in Japanese on export). Few, large requests: `batch` lines
    each, at the pace in settings (ai_rpm); fewer lines at a time for a model on this computer."""
    opts = {**{"keep_honorifics": settings.get("keep_honorifics", True)}, **(opts or {})}
    terms = glossary.parse(str(opts.get("glossary") or ""))
    todo = [i for i, c in enumerate(cues) if (c.get("ja") or "").strip() and not (only_missing and (c.get("en") or "").strip())]
    if style_of(settings) == "gemma":
        return _translate_gemma(cues, settings, terms, todo, progress, on_batch)
    batch = effective_batch(settings, batch)
    total = max(1, len(todo))
    for rnd in range(3):                                # round 1: everything; rounds 2 and 3: only what the service skipped
        ids_all = todo if rnd == 0 else [i for i in todo if not cues[i].get("en")]
        for s in range(0, len(ids_all), batch):
            ids = ids_all[s:s + batch]
            before = [i for i in range(ids[0] - 1, -1, -1) if cues[i].get("en")][:context][::-1]
            ctx = "".join(f"{cues[i]['ja']} => {cues[i]['en']}\n" for i in before)
            got = _ask(settings, opts, terms, cues, ids, ctx)
            got = _fix_merged(settings, opts, terms, cues, ids, ctx, got)
            got = _fix_names(settings, opts, terms, cues, ids, ctx, got)
            for i in ids:
                if got.get(i):
                    cues[i]["en"] = glossary.leak(got[i], terms)
            progress(sum(1 for i in todo if cues[i].get("en")) / total, "")
            on_batch(cues)                              # the page shows each batch, and it is saved, as soon as it is translated
        if all(cues[i].get("en") for i in todo):
            break
    return cues


def _ask(settings, opts, terms, cues, ids, ctx, strict=None) -> dict[int, str]:
    """Translate cues[ids] in one request: the lines are numbered 0.. in the request, followed by the next few lines as
    context only. Returns {cue index: English} for the lines that came back trustworthy."""
    sources = [cues[i]["ja"] for i in ids]
    after = [cues[k]["ja"] for k in range(ids[-1] + 1, min(len(cues), ids[-1] + 1 + AFTER)) if cues[k].get("ja")] if ids == list(range(ids[0], ids[-1] + 1)) else []
    body = "\n".join(tags.wrap(t, n) for n, t in enumerate(sources)) + "".join(f"\n[CONTEXT]{t}[/CONTEXT]" for t in after)
    user = (f"Earlier lines, for context only (Japanese => English):\n{ctx}\n" if ctx else "") + "Translate these lines:\n" + body
    use = strict or glossary.relevant(terms, "\n".join(sources + after))
    reply = _chat(settings, _system(opts, use if not strict else glossary.relevant(terms, "\n".join(sources)), strict), user)
    got = tags.extract(reply, len(ids), sources, sources + after)
    if not any(got):                                    # a model that ignored the tags and sent the old JSON shape
        old = _parse(reply)
        by_cue = any(i in old for i in ids)                 # it numbered by cue, or from 0 in this request
        got = [(old.get(i) if by_cue else old.get(n)) or "" for n, i in enumerate(ids)]
    return {i: got[n] for n, i in enumerate(ids) if got[n]}


def _fix_merged(settings, opts, terms, cues, ids, ctx, got) -> dict[int, str]:
    """Neighbouring lines that came back as the same English were probably merged: ask for each of them on its own."""
    present = [i for i in ids if got.get(i)]
    dup = tags.adjacent_duplicates([got.get(i, "") for i in ids], [cues[i]["ja"] for i in ids])
    for n in dup:
        i = ids[n]
        one = _ask(settings, opts, terms, cues, [i], ctx).get(i, "")
        if one:
            got[i] = one
        elif n < len(ids) and i in got and got[i] and i in present:
            got.pop(i, None)                            # unsure: leave it for the next round
    return got


def _fix_names(settings, opts, terms, cues, ids, ctx, got) -> dict[int, str]:
    """A line whose Japanese holds a glossary name that is not in the English gets one strict retry; the better of the two stays."""
    if not terms:
        return got
    for i in ids:
        if not got.get(i):
            continue
        bad = glossary.violations(cues[i]["ja"], got[i], terms)
        if not bad:
            continue
        try:
            again = _ask(settings, opts, terms, cues, [i], ctx, strict=bad).get(i, "")
        except TranslateError as e:
            if not e.transient:
                raise
            continue
        if again and len(glossary.violations(cues[i]["ja"], again, terms)) < len(bad):
            got[i] = again
    return got


# ---- TranslateGemma: one line per request, its own prompt --------------------------------------------------------

_GEMMA = ("<start_of_turn>user\nYou are a professional Japanese (ja) to English (en) translator. Your goal is to accurately convey the "
          "meaning and nuances of the original Japanese text while adhering to English grammar, vocabulary, and cultural sensitivities.\n"
          "Produce only the English translation, without any additional explanations or commentary. Please translate the following "
          "Japanese text into English:\n\n\n{text}<end_of_turn>\n<start_of_turn>model\n")


def _first_line(raw: str) -> str:
    """The 4B model sometimes lists synonyms for a short line: only the first line is the translation."""
    return next((l.strip() for l in (raw or "").strip().splitlines() if l.strip()), "")


def _gemma_line(settings: dict, ja: str) -> str:
    base = (settings.get("base_url") or "").rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    model, prompt = (settings.get("ai_model") or "").strip(), _GEMMA.format(text=ja.strip())
    cap = min(2048, max(64, int(len(ja) * 2) + 32))      # a runaway answer ends in seconds, not minutes
    if settings.get("provider") == "ollama":              # Ollama's raw mode skips its own template, which would wrap this prompt again
        url = root + "/api/generate"
        body = {"model": model, "prompt": prompt, "raw": True, "stream": False,
                "options": {"temperature": 0, "num_predict": cap, "stop": ["<end_of_turn>"]}}
        pick = lambda d: d.get("response")
    else:                                                 # LM Studio, llama.cpp, vLLM: the plain completion endpoint
        url = base + "/completions"
        body = {"prompt": "<bos>" + prompt, "temperature": 0, "max_tokens": cap, "stop": ["<end_of_turn>"], **({"model": model} if model else {})}
        pick = lambda d: d["choices"][0].get("text")
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + settings["api_key"]} if settings.get("api_key") else {})})
    last = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                text = pick(json.load(r))
            if not isinstance(text, str):
                raise ValueError("unexpected answer")
            return _first_line(text)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise TranslateError(f"The local AI does not know the address or model ({url}, {model}). " + e.read().decode("utf-8", "replace")[:200])
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError, KeyError, IndexError) as e:
            last = str(getattr(e, "reason", e))
        if attempt < 2 and not _FAST:
            time.sleep(2.0 * (attempt + 1))
    raise TranslateError(f"The local AI could not be reached ({last}). Is it running?", transient=True)


def _translate_gemma(cues, settings, terms, todo, progress, on_batch) -> list[dict]:
    total = max(1, len(todo))
    for n, i in enumerate(todo, 1):
        cues[i]["en"] = glossary.leak(_gemma_line(settings, cues[i]["ja"]), terms)      # no context or glossary in its prompt: it follows only its own
        progress(n / total, "")
        if n % 5 == 0 or n == len(todo):
            on_batch(cues)
    return cues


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
