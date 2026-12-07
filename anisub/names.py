"""Finding the names in an episode, for people who cannot read Japanese: the people (a word followed by -san, -kun,
-chan, -sama, -senpai, -sensei...) and the katakana words that come up again and again (names, places, techniques).
Each gets a suggested English spelling, so the glossary only needs a glance and a fix."""
import re
from collections import Counter

from . import config, translate

HONOR = r"(?:さん|くん|君|ちゃん|さま|様|せんぱい|先輩|せんせい|先生|どの|殿|たん|っち|氏)"
NAME = r"([一-龥々ぁ-んァ-ヶー]{1,6}?)"
_PERSON = re.compile(NAME + HONOR)
_KATAKANA = re.compile(r"[ァ-ヶー]{3,}")
_NOT_NAMES = {"お", "ご", "み", "こ", "そ", "あ", "どな", "だれ", "誰", "みな", "皆", "お客", "お母", "お父", "お兄", "お姉", "こちら", "あちら", "そちら"}


def find(cues: list[dict], min_count: int = 2, limit: int = 40) -> list[dict]:
    """Candidates, most frequent first: [{"ja", "count", "example", "hits": [{"start", "end", "text"}]}]."""
    seen, example, hits = Counter(), {}, {}
    for c in cues:
        text = c.get("ja") or ""
        found = {m.group(1) for m in _PERSON.finditer(text)} | set(_KATAKANA.findall(text))
        for w in found:
            if w in _NOT_NAMES or re.fullmatch(r"[ぁ-ん]{1,2}", w):
                continue
            seen[w] += 1
            example.setdefault(w, text)
            if len(hits.setdefault(w, [])) < 6 and "start" in c:       # where it is said, so a person can listen to it
                hits[w].append({"start": c["start"], "end": c.get("end", c["start"] + 2), "text": text})
    out = [{"ja": w, "count": n, "example": example[w], "hits": hits[w]} for w, n in seen.most_common() if n >= min_count]
    return out[:limit]


def _romaji(words: list[str]) -> dict[str, str]:
    try:
        import pykakasi
    except ImportError:
        return {}
    kk = pykakasi.kakasi()
    return {w: "".join(p["hepburn"] for p in kk.convert(w)).capitalize() for w in words}


def suggest(cands: list[dict], settings: dict) -> list[dict]:
    """Add "en" to each candidate: the AI's spelling when one is set up (it knows foreign names and spells them as English
    does), otherwise a plain romaji reading. Anything the AI leaves out falls back to the reading."""
    plain = _romaji([c["ja"] for c in cands])
    ai = {}
    if cands and config.ai_ready(settings):
        lines = "\n".join(f"{i}: {c['ja']}   (heard in: {c['example'][:40]})" for i, c in enumerate(cands))
        try:
            ai = translate._parse(translate._chat(settings,
                "You help a person who cannot read Japanese. For each numbered Japanese name, place or term from an anime, give the "
                "usual English spelling (Hepburn romaji for Japanese names, the English word for foreign words written in katakana). "
                'Reply ONLY with a JSON array: [{"i": <number>, "en": "<spelling>"}].', lines, tries=2))
        except translate.TranslateError:
            ai = {}
    return [{**c, "en": ai.get(i) or plain.get(c["ja"], "")} for i, c in enumerate(cands)]
