"""Where things live and the settings the person can change. Nothing here touches the network."""
import json, os, re, sys, threading
from pathlib import Path


def _default_data() -> Path:
    if os.environ.get("ANISUB_DATA"):
        return Path(os.environ["ANISUB_DATA"])
    if getattr(sys, "frozen", False):               # a packaged .exe keeps its data next to itself
        return Path(sys.executable).resolve().parent / "data"
    return Path(__file__).resolve().parent.parent / "data"


DATA = _default_data()
JOBS = DATA / "jobs"
MODELS = DATA / "models"
SETTINGS_FILE = DATA / "settings.json"

PRESETS = {                                          # AI services that speak the OpenAI chat format
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "google/gemini-2.5-flash"),
    "ollama": ("http://localhost:11434/v1", "translategemma:4b"),           # a model running on this computer; no key needed
    "lmstudio": ("http://localhost:1234/v1", ""),
    "custom": ("", ""),
}


def is_local(url: str) -> bool:
    return bool(re.match(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:|/|$)", (url or "").strip(), re.I))


def ai_ready(s: dict | None = None) -> bool:
    """An AI service is set up: an address, and a key unless the service runs on this computer."""
    s = s or load()
    return bool((s.get("base_url") or "").strip() and (s.get("api_key") or is_local(s.get("base_url"))))

DEFAULTS = {
    "provider": "gemini", "base_url": PRESETS["gemini"][0], "ai_model": PRESETS["gemini"][1], "api_key": "",
    "asr_model": "auto",          # auto: a large model on a video card, a small one on the processor
    "offline_model": "auto",      # the Whisper model for the offline English (any faster-whisper model name or folder)
    "device": "auto",             # auto | cuda | cpu
    "max_chars": 28,              # longest Japanese subtitle line before it is cut
    "keep_honorifics": True,      # -san, -kun, -senpai stay in the English
    "ai_rpm": 12,                 # most requests a minute sent to the AI service (free plans are strict; lower is gentler)
    "ai_style": "auto",           # auto | chat | gemma: how the AI is asked (see translate.style_of)
    "ai_batch": 40,               # lines per request: fewer, larger requests
}

_lock = threading.Lock()


def load() -> dict:
    with _lock:
        try:
            s = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = {}
    s = {**DEFAULTS, **{k: v for k, v in s.items() if k in DEFAULTS}}
    for env, key in (("ANISUB_API_KEY", "api_key"), ("ANISUB_BASE_URL", "base_url"), ("ANISUB_AI_MODEL", "ai_model"),
                     ("ANISUB_ASR_MODEL", "asr_model"), ("ANISUB_OFFLINE_MODEL", "offline_model"), ("ANISUB_DEVICE", "device")):
        if os.environ.get(env):
            s[key] = os.environ[env]
    return s


def save(new: dict) -> dict:
    cur = load()
    for k, v in new.items():
        if k not in DEFAULTS:
            continue
        if k in ("asr_model", "offline_model"):
            v = str(v or "auto").strip()[:200] or "auto"
        if k == "ai_style" and v not in ("auto", "chat", "gemma"):
            continue
        if k == "api_key" and v in (None, "", "••••"):      # the page never gets the key back, so "unchanged" is not "erase"
            continue
        cur[k] = v
    if new.get("provider") in PRESETS and new["provider"] != "custom":
        cur["base_url"], cur["ai_model"] = [new.get(k) or PRESETS[new["provider"]][i] for i, k in enumerate(("base_url", "ai_model"))]
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    with _lock:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # the key is readable by this user only
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({k: cur[k] for k in DEFAULTS}, f, ensure_ascii=False, indent=1)
        tmp.replace(SETTINGS_FILE)
    return public(cur)


def public(s: dict | None = None) -> dict:
    s = dict(s or load())
    s["has_key"] = bool(s.get("api_key"))
    s["ai_ready"] = ai_ready(s)
    s["api_key"] = ""
    return s
