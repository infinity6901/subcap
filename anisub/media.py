"""ffmpeg and ffprobe: looking inside a video, pulling its sound out, and putting subtitles into it."""
import json, shutil, subprocess
from pathlib import Path

_NOWIN = {"creationflags": 0x08000000} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}     # no console flash on Windows


class MediaError(Exception):
    pass


def have_ffmpeg() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def probe(path: Path) -> dict:
    """{"duration": seconds, "audio": [{"index", "lang", "title", "channels"}], "width", "height", "has_video"}"""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, **_NOWIN)
    except FileNotFoundError:
        raise MediaError("ffmpeg is not installed. Install it and make sure `ffmpeg` and `ffprobe` run from a terminal.")
    if r.returncode != 0:
        raise MediaError("That file could not be read as a video or audio file.")
    d = json.loads(r.stdout or "{}")
    audio, v = [], None
    for s in d.get("streams", []):
        if s.get("codec_type") == "audio":
            tags = {k.lower(): v for k, v in (s.get("tags") or {}).items()}
            audio.append({"index": s["index"], "lang": (tags.get("language") or "").lower(), "title": tags.get("title", ""), "channels": s.get("channels", 2)})
        elif s.get("codec_type") == "video" and v is None and s.get("disposition", {}).get("attached_pic", 0) == 0:
            v = s
    dur = float((d.get("format") or {}).get("duration") or 0)
    return {"duration": dur, "audio": audio, "width": (v or {}).get("width", 0), "height": (v or {}).get("height", 0), "has_video": v is not None}


def pick_audio(info: dict, want: int | None = None) -> int | None:
    """The audio stream to listen to: the one asked for, else Japanese (jpn/ja or "japan" in the title), else the first."""
    streams = info["audio"]
    if not streams:
        return None
    if want is not None and any(s["index"] == want for s in streams):
        return want
    for s in streams:
        if s["lang"] in ("jpn", "ja", "jp", "japanese") or "japan" in s["title"].lower() or "日本" in s["title"]:
            return s["index"]
    return streams[0]["index"]


def extract_audio(src: Path, dst: Path, stream: int | None) -> None:
    """16 kHz mono wav: what the speech model wants. Speech is lifted a little against loud music with a gentle filter."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    cmd += ["-map", f"0:{stream}"] if stream is not None else []
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-af", "highpass=f=80,lowpass=f=7600", "-c:a", "pcm_s16le", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **_NOWIN)
    if r.returncode != 0 or not dst.exists():
        raise MediaError("The sound could not be taken out of that file: " + (r.stderr or "")[-300:].strip())


def mux(src: Path, subs: list[tuple[Path, str, str]], dst: Path) -> None:
    """Put subtitle files into a copy of the video as selectable tracks (nothing is re-encoded). subs: (file, lang, title)."""
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    for f, _, _ in subs:
        cmd += ["-i", str(f)]
    cmd += ["-map", "0"] + [x for i in range(len(subs)) for x in ("-map", f"{i + 1}")]
    cmd += ["-c", "copy", "-c:s", "ass" if dst.suffix == ".mkv" and all(f.suffix == ".ass" for f, _, _ in subs) else ("srt" if dst.suffix == ".mkv" else "mov_text")]
    for i, (_, lang, title) in enumerate(subs):
        cmd += [f"-metadata:s:s:{i}", f"language={lang}", f"-metadata:s:s:{i}", f"title={title}"]
    cmd += [str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **_NOWIN)
    if r.returncode != 0 or not dst.exists():
        raise MediaError("The subtitles could not be put into the video: " + (r.stderr or "")[-300:].strip())


def _filter_path(p: Path) -> str:
    """A file path written the way ffmpeg's subtitles filter wants it (colons and backslashes escaped)."""
    s = str(p.resolve()).replace("\\", "/")
    return s.replace(":", "\\:").replace("'", "\\'").replace(",", "\\,").replace("[", "\\[").replace("]", "\\]")


def burn(src: Path, ass: Path, dst: Path) -> None:
    """Draw the subtitles onto the picture (a new video file). Tries the video card first, then the processor."""
    vf = f"subtitles='{_filter_path(ass)}'"
    for enc in (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"], ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast"]):
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, *enc, "-c:a", "copy", str(dst)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **_NOWIN)
        if r.returncode == 0 and dst.exists():
            return
        dst.unlink(missing_ok=True)
    raise MediaError("The subtitles could not be drawn onto the video: " + (r.stderr or "")[-300:].strip())
