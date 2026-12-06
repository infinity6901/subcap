"""Japanese to English, two ways.

* AI: any service that speaks the OpenAI chat format (Gemini, OpenAI, OpenRouter, a local server). Lines go in small
  batches with the lines just before them and a list of names, so characters keep the same name and the tone carries on.
* Offline: Whisper's own "translate to English" pass, laid over the Japanese cues by time (see subs.align_by_time).
"""
import json, re, time, urllib.error, urllib.request


class TranslateError(Exception):
    """Something the person can fix (a wrong key, no connection); the message says what."""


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
    base = (settings.get("base_url") or "").rstrip("/")
    if not base or not settings.get("api_key"):
        raise TranslateError("No AI service is set up. Open Settings and add a key, or choose the offline translation.")
    body = json.dumps({"model": settings.get("ai_model"), "temperature": 0.3,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(base + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + settings["api_key"]})
    last = ""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            return data["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code in (401, 403):
                raise TranslateError(f"The AI service refused the key (HTTP {e.code}). Check it in Settings. {detail}")
            if e.code == 404:
                raise TranslateError(f"The AI service does not know the address or model ({settings.get('base_url')}, {settings.get('ai_model')}). {detail}")
            if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                raise TranslateError(f"The AI service said HTTP {e.code}: {detail}")
            wait = e.headers.get("Retry-After") if e.headers else None
            last = f"HTTP {e.code}"
            delay = min(60.0, float(wait)) if wait and wait.replace(".", "", 1).isdigit() else min(30.0, 2.0 * (2 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last, delay = str(getattr(e, "reason", e)), min(30.0, 2.0 * (2 ** attempt))
        except (KeyError, IndexError, ValueError):
            last, delay = "an answer in an unexpected shape", 1.0
        if attempt + 1 < tries:
            time.sleep(delay if not _FAST else 0)
    raise TranslateError(f"The AI service could not be reached ({last}). Check the connection and try again.")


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
                 batch: int = 30, context: int = 6, on_batch=lambda cues: None) -> list[dict]:
    """Fill each cue's "en". Lines that cannot be translated stay empty (and are shown in Japanese on export)."""
    opts = {**{"keep_honorifics": settings.get("keep_honorifics", True)}, **(opts or {})}
    system = _system(opts)
    todo = [i for i, c in enumerate(cues) if (c.get("ja") or "").strip()]
    done = 0
    for s in range(0, len(todo), batch):
        ids = todo[s:s + batch]
        before = [i for i in range(todo[s] - 1, -1, -1) if cues[i].get("en")][:context][::-1]
        ctx = "".join(f"{cues[i]['ja']} => {cues[i]['en']}\n" for i in before)
        got = _ask(settings, system, cues, ids, ctx)
        missing = [i for i in ids if not got.get(i)]
        if missing:                                    # ask again for just those, then one by one
            got.update(_ask(settings, system, cues, missing, ctx))
            for i in [i for i in missing if not got.get(i)]:
                got.update(_ask(settings, system, cues, [i], ctx))
        for i in ids:
            cues[i]["en"] = got.get(i, "")
        done += len(ids)
        progress(done / max(1, len(todo)), "")
        on_batch(cues)                                 # the page shows each batch as soon as it is translated
    return cues


def _ask(settings, system, cues, ids, ctx) -> dict[int, str]:
    lines = "\n".join(f"{i}: {cues[i]['ja']}" for i in ids)
    user = (f"Earlier lines, for context only (Japanese => English):\n{ctx}\n" if ctx else "") + f"Translate these lines:\n{lines}"
    got = _parse(_chat(settings, system, user))
    return {i: got[i] for i in ids if i in got and got[i]}


def parse_glossary(text: str) -> str:
    """Keep only 'ja = en' lines (a person may paste with blank lines and comments)."""
    return "\n".join(l.strip() for l in (text or "").splitlines() if re.search(r"\S\s*[=＝:：]\s*\S", l) and not l.lstrip().startswith("#"))
