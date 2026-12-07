"""Reading the AI's answer safely. Lines go out as [TRANSLATE_0]…[/TRANSLATE_0] and come back the same way, so every
translation is tied to the line it belongs to by its number, never by its position. Small models slip in a few known
ways (they merge two lines, copy a neighbour, count from 1, answer in chat); each is caught here, and a caught line is
left empty so the caller asks again for just that line. A line missing at the right place beats one at the wrong place."""
import re

_TAG = re.compile(r"\[TRANSLATE_(\d+)\]([\s\S]*?)\[/TRANSLATE_\1\]", re.I)
_MARKERS = re.compile(r"\[/?(?:TRANSLATE(?:_\d+)?|CONTEXT)\]", re.I)
_INVISIBLE = re.compile(r"[​‌‍⁠﻿]")


def blank(s: str | None) -> bool:
    return not _INVISIBLE.sub("", s or "").strip()


def wrap(text: str, i: int = 0) -> str:
    return f"[TRANSLATE_{i}]{text}[/TRANSLATE_{i}]"


def extract(reply: str, n: int, sources: list[str] | None = None, window: list[str] | None = None) -> list[str]:
    """The n translations in `reply`, "" for any that are missing or not trusted.
    `sources` are the Japanese lines asked for; `window` also holds the context lines the model saw."""
    out = [""] * n
    one_based = False
    for m in _TAG.finditer(reply or ""):
        i = int(m.group(1))
        if 0 <= i < n and not out[i]:
            out[i] = _MARKERS.sub("", m.group(2)).strip()
        elif i == n:
            one_based = True
    if n > 1 and one_based and not out[0]:
        return [""] * n                      # numbered 1..n instead of 0..n-1: every line would sit one place off
    blank_src = lambda k: sources is not None and blank(sources[k] if k < len(sources) else "x")
    ok = [bool(r) or blank_src(k) for k, r in enumerate(out)]
    for k in range(1, n):                    # a model that put a whole sentence into one tag and left the next one empty
        if ok[k]:
            continue
        j = k - 1
        while j >= 0 and blank_src(j):
            j -= 1
        if j >= 0 and ok[j]:
            out[j] = ""
    seen = {(x or "").strip() for x in (window if window is not None else sources or []) if (x or "").strip()}
    own = {out[k].strip() for k in range(n) if out[k].strip() and sources and out[k].strip() == (sources[k] or "").strip()}
    for k in range(n):                       # a slot that copies a DIFFERENT Japanese line instead of translating
        c = out[k].strip()
        if c and not (sources and c == (sources[k] or "").strip()) and c in seen and c not in own:
            out[k] = ""
    return out


def adjacent_duplicates(results: list[str], sources: list[str]) -> list[int]:
    """Positions of neighbouring lines whose Japanese differs but whose English came out identical: the model merged
    them. Only a trigger to ask again line by line (a real repeat comes back the same, so nothing is lost)."""
    hit = set()
    for j in range(len(results) - 1):
        a, b = (results[j] or "").strip(), (results[j + 1] or "").strip()
        if not a or a != b:
            continue
        sa, sb = (sources[j] or "").strip(), (sources[j + 1] or "").strip()
        if blank(sa) or blank(sb) or sa == sb:
            continue
        hit.update((j, j + 1))
    return sorted(hit)
