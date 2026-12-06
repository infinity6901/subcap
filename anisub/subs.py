"""Subtitle cues: shaping them, reading and writing SRT / WebVTT / ASS.

A cue is a dict: {"start": seconds, "end": seconds, "ja": "...", "en": "..."}. Either text may be empty.
Everything here is plain functions on lists of cues, so it is easy to test without audio or a model.
"""
import re

MODES = ("ja", "en", "both")


# ---- time --------------------------------------------------------------------------------------------------------

def _hms(t: float, comma: bool, cs: bool = False) -> str:
    t = max(0.0, float(t))
    if cs:                                        # ASS: H:MM:SS.cc
        total = int(round(t * 100)); h, rem = divmod(total, 360000); m, rem = divmod(rem, 6000); s, c = divmod(rem, 100)
        return f"{h}:{m:02d}:{s:02d}.{c:02d}"
    total = int(round(t * 1000)); h, rem = divmod(total, 3600000); m, rem = divmod(rem, 60000); s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{',' if comma else '.'}{ms:03d}"


def parse_time(text: str) -> float:
    m = re.match(r"^\s*(?:(\d+):)?(\d+):(\d+)[,.](\d{1,3})\s*$", text)
    if not m:
        raise ValueError(f"not a time: {text!r}")
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


# ---- shaping -----------------------------------------------------------------------------------------------------

_BREAKS = "。！？!?、，,…　 "                      # where a long Japanese line may be cut, best cut first
_STRONG = "。！？!?…"


def split_text(text: str, limit: int) -> list[str]:
    """Cut `text` into pieces of at most `limit` characters, at punctuation where there is some near the middle."""
    text = text.strip()
    if limit <= 0 or len(text) <= limit:
        return [text] if text else []
    pieces, rest = [], text
    while len(rest) > limit:
        window = rest[:limit + 1]
        cut = -1
        for chars in (_STRONG, _BREAKS):          # the last strong break in the window, else the last weak one
            idx = max((window.rfind(c) for c in chars), default=-1)
            if idx >= limit // 3:
                cut = idx + 1
                break
        if cut <= 0:
            cut = limit
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return [p for p in pieces if p]


def _word_times(words, parts: list[str]):
    """Where each piece of a split line starts and ends, from the times of its words. None when the words do not spell the
    same text as the pieces (then the caller divides the time by length instead)."""
    spans, pos = [], 0
    for ws, we, wt in words:
        t = "".join(wt.split())
        spans.append((pos, pos + len(t), ws, we)); pos += len(t)
    if pos != sum(len("".join(p.split())) for p in parts) or "".join("".join(w[2].split()) for w in words) != "".join("".join(p.split()) for p in parts):
        return None
    out, a = [], 0
    for p in parts:
        n = len("".join(p.split()))
        if n == 0:
            return None
        first = next(s for s in spans if s[1] > a); last = next(s for s in spans if s[1] >= a + n)
        out.append((first[2], last[3])); a += n
    return [(s, min(e, out[i + 1][0]) if i + 1 < len(out) else e) for i, (s, e) in enumerate(out)]


def shape(cues: list[dict], max_chars: int = 28, min_len: float = 0.8, max_len: float = 7.0, gap: float = 0.04) -> list[dict]:
    """Make cues comfortable to read: no overlap, long ones split in proportion to their text, tiny ones kept on screen
    long enough (borrowing from the silence after them, never from the next cue)."""
    out: list[dict] = []
    for c in sorted((c for c in cues if (c.get("ja") or c.get("en") or "").strip() and c["end"] > c["start"]),
                    key=lambda c: (c["start"], c["end"])):
        text, en = (c.get("ja") or "").strip(), (c.get("en") or "").strip()
        parts = split_text(text, max_chars)
        if len(parts) == 1 and c["end"] - c["start"] > max_len and len(text) > 8:
            parts = split_text(text, len(text) // 2 + 1)             # too long on screen: two halves
        if len(parts) <= 1:
            out.append({"start": c["start"], "end": c["end"], "ja": text, "en": en})
            continue
        times = _word_times(c.get("words") or [], parts)
        if times:                                                    # cut where the words really are
            for i, (p, (t0, t1)) in enumerate(zip(parts, times)):
                out.append({"start": t0, "end": t1, "ja": p, "en": en if i == 0 else ""})
            continue
        total, t = sum(len(p) for p in parts), c["start"]
        for i, p in enumerate(parts):                                # no word times: in proportion to the text
            d = (c["end"] - c["start"]) * len(p) / total
            out.append({"start": t, "end": t + d, "ja": p, "en": en if i == 0 else ""})
            t += d
    for i, c in enumerate(out):                    # no overlap; give short cues time to be read
        nxt = out[i + 1]["start"] if i + 1 < len(out) else None
        if nxt is not None and c["end"] > nxt - gap:
            c["end"] = max(c["start"] + 0.05, nxt - gap)
        if c["end"] - c["start"] < min_len:
            want = c["start"] + min_len
            c["end"] = min(want, nxt - gap) if nxt is not None else want
            c["end"] = max(c["end"], c["start"] + 0.05)
    for c in out:
        c["start"] = round(c["start"], 3); c["end"] = round(c["end"], 3)
    return out


def align_by_time(cues: list[dict], segments: list[dict]) -> list[dict]:
    """Put each translated segment ({"start","end","text"}) on the cue it overlaps most. Cues that get nothing stay
    empty; cues that get several join them in order."""
    got: dict[int, list[str]] = {}
    for s in sorted(segments, key=lambda s: s["start"]):
        best, best_ov = None, 0.0
        for i, c in enumerate(cues):
            ov = min(c["end"], s["end"]) - max(c["start"], s["start"])
            if ov > best_ov:
                best, best_ov = i, ov
        if best is None:                           # in a silence: the nearest cue by middle point
            mid = (s["start"] + s["end"]) / 2
            best = min(range(len(cues)), key=lambda i: abs((cues[i]["start"] + cues[i]["end"]) / 2 - mid), default=None)
        if best is not None and s["text"].strip():
            got.setdefault(best, []).append(s["text"].strip())
    return [{**c, "en": " ".join(got.get(i, []))} for i, c in enumerate(cues)]


# ---- writing -----------------------------------------------------------------------------------------------------

def lines_for(c: dict, mode: str, first: str = "en") -> list[str]:
    """The text lines of one cue for a mode. In "both", `first` says which language goes on top."""
    ja, en = (c.get("ja") or "").strip(), (c.get("en") or "").strip()
    if mode == "ja":
        return [ja] if ja else []
    if mode == "en":
        return [en or ja] if (en or ja) else []     # an untranslated line is better shown in Japanese than left blank
    pair = [en, ja] if first == "en" else [ja, en]
    return [x for x in pair if x]


def to_srt(cues: list[dict], mode: str = "en", first: str = "en") -> str:
    out, n = [], 0
    for c in cues:
        lines = lines_for(c, mode, first)
        if not lines:
            continue
        n += 1
        out.append(f"{n}\n{_hms(c['start'], True)} --> {_hms(c['end'], True)}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


def to_vtt(cues: list[dict], mode: str = "en", first: str = "en") -> str:
    out = ["WEBVTT\n"]
    for c in cues:
        lines = lines_for(c, mode, first)
        if lines:
            out.append(f"{_hms(c['start'], False)} --> {_hms(c['end'], False)}\n" + "\n".join(lines) + "\n")
    return "\n".join(out)


def _ass_text(s: str) -> str:
    return s.replace("\\", "＼").replace("{", "｛").replace("}", "｝").replace("\n", "\\N")


def to_ass(cues: list[dict], mode: str = "en", first: str = "en", width: int = 1920, height: int = 1080, font: str = "Arial", size: int = 56) -> str:
    """ASS with a main style at the bottom and, in "both", the second language smaller above it (or under, see `first`)."""
    small = max(12, int(size * 0.68))
    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {width}\nPlayResY: {height}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Main,{font},{size},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,3,1,2,60,60,50,1\n"
            f"Style: Second,{font},{small},&H0000E6FF,&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,1,2,60,60,{50 + int(size * 1.25)},1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    out = [head]
    for c in cues:
        ja, en = (c.get("ja") or "").strip(), (c.get("en") or "").strip()
        t0, t1 = _hms(c["start"], False, cs=True), _hms(c["end"], False, cs=True)
        if mode == "both" and ja and en:
            main, second = (en, ja) if first == "en" else (ja, en)
            out.append(f"Dialogue: 0,{t0},{t1},Main,,0,0,0,,{_ass_text(main)}")
            out.append(f"Dialogue: 0,{t0},{t1},Second,,0,0,0,,{_ass_text(second)}")
        else:
            lines = lines_for(c, mode, first)
            if lines:
                out.append(f"Dialogue: 0,{t0},{t1},Main,,0,0,0,,{_ass_text(chr(10).join(lines))}")
    return "\n".join(out) + "\n"


FORMATS = {"srt": (to_srt, "text/plain; charset=utf-8"), "vtt": (to_vtt, "text/vtt; charset=utf-8"), "ass": (to_ass, "text/plain; charset=utf-8")}


# ---- reading -----------------------------------------------------------------------------------------------------

def parse_srt(text: str, lang: str = "ja") -> list[dict]:
    """Read an SRT (or the cue part of a VTT) into cues, putting its text in `lang`."""
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("﻿", "").strip()):
        lines = [l for l in block.split("\n") if l.strip()]
        i = next((k for k, l in enumerate(lines) if "-->" in l), None)
        if i is None:
            continue
        a, b = (x.strip().split(" ")[0] for x in lines[i].split("-->", 1))
        try:
            cues.append({"start": parse_time(a), "end": parse_time(b), "ja": "", "en": "", lang: "\n".join(lines[i + 1:]).strip()})
        except ValueError:
            continue
    return cues
