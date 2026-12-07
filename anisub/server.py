"""The web app: a small FastAPI server on this computer, plus one page (web/index.html)."""
import os, re, shutil, tempfile, threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from . import __version__, asr, config, jobs, media, names, subs, tools, translate

WEB = Path(__file__).resolve().parent.parent / "web"
if not WEB.exists():                                       # a packaged .exe unpacks the page next to the code
    import sys
    WEB = Path(getattr(sys, "_MEIPASS", ".")) / "web"

@asynccontextmanager
async def _lifespan(_app):
    config.JOBS.mkdir(parents=True, exist_ok=True)
    jobs.load_all()
    if not os.environ.get("ANISUB_NO_CUDA_DLLS"):
        tools.add_cuda_dlls()                              # before the speech engine is first loaded
    tools.start_check()                                    # finds, or on Windows fetches, ffmpeg without holding the page up
    yield


app = FastAPI(title="AniSub", version=__version__, lifespan=_lifespan)
VIDEO_EXT = {".mkv", ".mp4", ".webm", ".avi", ".mov", ".m4v", ".ts", ".flv", ".wmv", ".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus", ".aac"}


def _job(jid: str) -> dict:
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "No such job")
    return j


def _local(request: Request) -> bool:
    """Reading files by path is only for the person sitting at this computer."""
    host = request.client.host if request.client else ""
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def _safe_name(s: str) -> str:
    return re.sub(r"[^\w.\- ()\[\]]+", "_", s, flags=re.UNICODE).strip(" .") or "episode"


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status():
    s = config.load()
    model, dev, _ = asr.Engine.pick(s)
    off = asr.Engine.pick(s, "translate")[0]
    return {"offline_model": off, "translate_models": asr.TRANSLATE_CHOICES, "version": __version__, "ffmpeg": tools.ready(), "ffmpeg_busy": tools.state["busy"], "ffmpeg_message": tools.state["message"], "model": model, "device": dev,
            "models": asr.MODEL_CHOICES, "presets": {k: {"base_url": v[0], "ai_model": v[1]} for k, v in config.PRESETS.items()},
            "settings": config.public(s)}


@app.post("/api/settings")
async def save_settings(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected an object")
    return config.save(body)


# ---- jobs --------------------------------------------------------------------------------------------------------

@app.get("/api/jobs")
def list_jobs():
    return jobs.listing()


@app.post("/api/jobs")
async def new_job(request: Request, file: UploadFile | None = File(None), path: str = Form(""), mode: str = Form("both"),
                  translator: str = Form("ai"), glossary: str = Form(""), notes: str = Form(""), track: str = Form(""),
                  keep_honorifics: str = Form("1"), max_chars: str = Form(""), review: str = Form("")):
    if not tools.ready():
        if tools.state["busy"]:
            raise HTTPException(409, "AniSub is still getting ffmpeg ready (" + (tools.state["message"] or "a moment") + "). Try again in a minute.")
        raise HTTPException(400, tools.state["message"] or "ffmpeg is not installed. Install it and restart AniSub.")
    off = asr.Engine.pick(config.load(), "translate")[0]
    if translator == "offline" and mode in ("en", "both") and not asr.can_translate(off):
        raise HTTPException(400, f"The offline English model ({off}) cannot translate: turbo, distil, Kotoba and English-only models were trained without it. Pick another in Settings.")
    opts = {"mode": mode, "translator": translator, "glossary": glossary, "notes": notes, "track": track,
            "keep_honorifics": keep_honorifics not in ("0", "false", ""), "review": review not in ("0", "false", ""), "max_chars": int(max_chars) if max_chars.isdigit() else None}
    if mode in ("en", "both") and translator == "ai" and not config.ai_ready():
        raise HTTPException(400, "Add an AI key in Settings first, or choose the offline translation.")
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in VIDEO_EXT:
            raise HTTPException(400, f"{ext or 'That'} is not a video or audio file AniSub knows.")
        jid_dir = Path(tempfile.mkdtemp(prefix="up-", dir=str(_ensure(config.DATA))))
        dst = jid_dir / ("video" + ext)
        with dst.open("wb") as f:
            while chunk := await file.read(1 << 20):
                f.write(chunk)
        try:
            job = jobs.create(dst, file.filename, opts, uploaded=True)
        except ValueError as e:
            shutil.rmtree(jid_dir, ignore_errors=True)
            raise HTTPException(400, str(e))
        shutil.rmtree(jid_dir, ignore_errors=True)
        return job
    if path.strip():
        if not _local(request):
            raise HTTPException(403, "Opening a file by its path only works from the computer AniSub runs on.")
        p = Path(path.strip().strip('"'))
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
            raise HTTPException(400, "No video or audio file at that path.")
        try:
            return jobs.create(p, p.name, opts)
        except ValueError as e:
            raise HTTPException(400, str(e))
    raise HTTPException(400, "Choose a file or give a path.")


def _ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


@app.get("/api/jobs/{jid}")
def one_job(jid: str):
    j = _job(jid)
    return {**j, "cues": jobs.cues(jid)}


@app.put("/api/jobs/{jid}/cues")
async def put_cues(jid: str, request: Request):
    _job(jid)
    body = await request.json()
    if not isinstance(body, list):
        raise HTTPException(400, "Expected a list of cues")
    return jobs.save_cues(jid, body)


@app.post("/api/jobs/{jid}/retranslate")
async def retranslate(jid: str, request: Request):
    _job(jid)
    body = await request.json()
    if body.get("translator", "ai") == "ai" and body.get("mode", "both") != "ja" and not config.ai_ready():
        raise HTTPException(400, "Add an AI key in Settings first, or choose the offline translation.")
    off = asr.Engine.pick(config.load(), "translate")[0]
    if body.get("translator") == "offline" and body.get("mode", "both") != "ja" and not asr.can_translate(off):
        raise HTTPException(400, f"The offline English model ({off}) cannot translate. Pick another in Settings.")
    j = jobs.retranslate(jid, body)
    if j is None:
        raise HTTPException(409, "That job is still running.")
    return j


@app.post("/api/jobs/{jid}/resume")
def resume(jid: str):
    """Carry on translating from where a stopped job left off (the lines already translated are kept)."""
    j = _job(jid)
    if j["translator"] == "ai" and not config.ai_ready():
        raise HTTPException(400, "Add an AI key in Settings first, or choose the offline translation.")
    r = jobs.resume(jid)
    if r is None:
        raise HTTPException(409, "There is nothing to resume: the job is running, or it never finished listening.")
    return r


@app.post("/api/jobs/{jid}/names")
async def find_names(jid: str):
    """Names heard in the episode with a suggested English spelling each, for a glossary a person can check without Japanese."""
    _job(jid)
    cands = names.find(jobs.cues(jid))
    return {"names": await _blocking(names.suggest, cands, config.load())}


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    _job(jid)
    return {"ok": jobs.cancel(jid)}


@app.delete("/api/jobs/{jid}")
def delete(jid: str):
    if not jobs.delete(jid):
        raise HTTPException(404, "No such job")
    return {"ok": True}


@app.get("/api/jobs/{jid}/video")
def video(jid: str):
    p = jobs.video_path(_job(jid))
    if not p:
        raise HTTPException(404, "The video file is not there")
    return FileResponse(p)                                  # Starlette answers range requests, so the player can seek


@app.get("/api/jobs/{jid}/download")
def download(jid: str, fmt: str = "srt", mode: str = "", first: str = "en", style: str = "default"):
    j = _job(jid)
    if fmt not in subs.FORMATS:
        raise HTTPException(400, "fmt must be srt, vtt or ass")
    mode = mode or j["mode"]
    if mode not in subs.MODES:
        raise HTTPException(400, "mode must be ja, en or both")
    cu = jobs.cues(jid)
    if not cu:
        raise HTTPException(409, "There are no subtitles yet")
    fn, mime = subs.FORMATS[fmt]
    first = first if first in ("en", "ja") else "en"
    body = fn(cu, mode, first, style=style) if fmt == "ass" else fn(cu, mode, first)
    stem = _safe_name(Path(j["name"]).stem)
    tag = {"ja": "ja", "en": "en", "both": "ja-en"}[mode]
    return Response(body.encode("utf-8-sig") if fmt != "vtt" else body.encode("utf-8"), media_type=mime,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{_q(stem)}.{tag}.{fmt}"})


def _q(s: str) -> str:
    from urllib.parse import quote
    return quote(s, safe="")


@app.post("/api/jobs/{jid}/export-video")
async def export_video(jid: str, request: Request):
    """Make a new video: the subtitles as tracks (fast, nothing re-encoded) or drawn onto the picture (slow)."""
    j = _job(jid)
    body = await request.json()
    how = body.get("how", "soft")
    mode = body.get("mode") or j["mode"]
    src = jobs.video_path(j)
    cu = jobs.cues(jid)
    if not src or not cu:
        raise HTTPException(409, "There is no video or no subtitles to use")
    out_dir = config.JOBS / jid / "export"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_name(Path(j["name"]).stem)
    try:
        if how == "burn":
            ass = out_dir / "subs.ass"
            ass.write_text(subs.to_ass(cu, mode, style=str(body.get("style") or "default")), encoding="utf-8")
            dst = out_dir / f"{stem}.subbed.mp4"
            await _blocking(media.burn, src, ass, dst)
        else:
            files = []
            if mode in ("ja", "both"):
                f = out_dir / "ja.srt"; f.write_text(subs.to_srt(cu, "ja"), encoding="utf-8"); files.append((f, "jpn", "Japanese"))
            if mode in ("en", "both"):
                f = out_dir / "en.srt"; f.write_text(subs.to_srt(cu, "en"), encoding="utf-8"); files.append((f, "eng", "English"))
            dst = out_dir / f"{stem}.subbed.mkv"
            await _blocking(media.mux, src, files, dst)
    except media.MediaError as e:
        raise HTTPException(500, str(e))
    return FileResponse(dst, filename=dst.name)


async def _blocking(fn, *args):
    import asyncio
    return await asyncio.get_running_loop().run_in_executor(None, lambda: fn(*args))


def free_port(host: str, start: int = 8421, tries: int = 40) -> int:
    """The first port from `start` that nothing is listening on (else any free one the system hands out)."""
    import socket
    for port in list(range(start, start + tries)) + [0]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            try:
                sk.bind((host, port))
                return sk.getsockname()[1]
            except OSError:
                continue
    raise OSError("no free port")


def main() -> None:
    import argparse, uvicorn, webbrowser
    ap = argparse.ArgumentParser(description="AniSub: subtitles for Japanese anime")
    ap.add_argument("--host", default=os.environ.get("ANISUB_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("ANISUB_PORT", "0")), help="default: the first free port from 8421")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    port = a.port or free_port(a.host)
    import logging                                         # Windows prints a harmless traceback whenever a browser tab closes its connection
    logging.getLogger("asyncio").addFilter(lambda r: "_call_connection_lost" not in r.getMessage())
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{a.host}:{port}")).start()
    print(f"AniSub {__version__}: open http://{a.host}:{port} in your browser (Ctrl+C to stop)")
    import faulthandler, traceback
    config.DATA.mkdir(parents=True, exist_ok=True)
    crash = open(config.DATA / "crash.log", "a", encoding="utf-8")      # a hard crash (a bad DLL, say) leaves its trace here
    faulthandler.enable(file=crash, all_threads=True)
    try:
        uvicorn.run(app, host=a.host, port=port, log_level="warning")
    except BaseException:
        traceback.print_exc()
        traceback.print_exc(file=crash)
        raise
    print("AniSub stopped.")


if __name__ == "__main__":
    main()
