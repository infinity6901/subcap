"""Finding, and on Windows fetching, the programs AniSub needs: ffmpeg and ffprobe. Also makes the NVIDIA libraries that
`pip install -r requirements-gpu.txt` brings visible to the speech engine.

Called once at startup, in the background, so the page opens at once and says what it is doing."""
import glob, io, os, shutil, subprocess, sys, threading, urllib.request, zipfile
from pathlib import Path

from . import config

IS_WIN = os.name == "nt"
EXE = ".exe" if IS_WIN else ""
# Where a Windows build of ffmpeg comes from when there is none: the usual "essentials" build, then BtbN's on GitHub.
WIN_URLS = ["https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"]

state = {"ok": False, "busy": False, "message": ""}
_lock = threading.Lock()


def bin_dir() -> Path:
    return config.DATA / "bin"


def _both(folder: Path | str) -> bool:
    return (Path(folder) / f"ffmpeg{EXE}").is_file() and (Path(folder) / f"ffprobe{EXE}").is_file()


def _works() -> bool:
    """ffmpeg and ffprobe are found by name and really run."""
    try:
        return all(shutil.which(n) and subprocess.run([n, "-version"], capture_output=True, timeout=20).returncode == 0 for n in ("ffmpeg", "ffprobe"))
    except (OSError, subprocess.SubprocessError):
        return False


def _candidates() -> list[str]:
    """Places ffmpeg tends to be on Windows even when the PATH of this window has not caught up with an install
    (a program started from Explorer keeps the PATH it had at login)."""
    out = [str(bin_dir())]
    if not IS_WIN:
        return out + ["/usr/local/bin", "/opt/homebrew/bin", "/usr/bin"]
    local, prog, home = os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", r"C:\Program Files"), str(Path.home())
    out += [os.path.join(local, r"Microsoft\WinGet\Links"), r"C:\ffmpeg\bin", os.path.join(prog, r"ffmpeg\bin"),
            r"C:\ProgramData\chocolatey\bin", os.path.join(home, r"scoop\shims")]
    for pat in (os.path.join(local, r"Microsoft\WinGet\Packages\*FFmpeg*\**\bin"), os.path.join(prog, r"ffmpeg*\bin"),
                os.path.join(home, r"scoop\apps\ffmpeg\current\bin")):
        out += glob.glob(pat, recursive=True)
    return out


def _use(folder: str) -> None:
    os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")


def _download(url: str, dst: Path, say) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "AniSub"})
    with urllib.request.urlopen(req, timeout=60) as r, dst.open("wb") as f:
        total, got, last = int(r.headers.get("Content-Length") or 0), 0, -1
        while chunk := r.read(1 << 20):
            f.write(chunk); got += len(chunk)
            pct = int(got * 100 / total) if total else int(got / 1048576)
            if pct != last:
                last = pct; say(f"Downloading ffmpeg… {pct}%" if total else f"Downloading ffmpeg… {pct} MB")


def _extract(zip_path: Path, folder: Path) -> None:
    """Take only ffmpeg and ffprobe out of the archive (whatever folder they sit in)."""
    folder.mkdir(parents=True, exist_ok=True)
    found = set()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name.lower()
            if name in (f"ffmpeg{EXE}", f"ffprobe{EXE}") and not info.is_dir():
                with z.open(info) as src, (folder / name).open("wb") as out:
                    shutil.copyfileobj(src, out)
                (folder / name).chmod(0o755)
                found.add(name)
    if len(found) < 2:
        raise OSError("the downloaded archive does not hold ffmpeg and ffprobe")


def ensure_ffmpeg(say=lambda m: None, urls: list[str] | None = None) -> bool:
    """True when ffmpeg and ffprobe can be run. Looks at the PATH, then the usual places, then (Windows only) downloads one
    into AniSub's own data folder. Elsewhere the message says how to install it."""
    if _works():
        return True
    for folder in _candidates():
        if _both(folder):
            _use(folder)
            if _works():
                return True
    if not IS_WIN:
        say("ffmpeg is not installed. Install it with your package manager (for example: sudo apt install ffmpeg, or brew install ffmpeg) and restart AniSub.")
        return False
    folder, last = bin_dir(), ""
    for url in urls or WIN_URLS:
        z = folder / "ffmpeg.zip"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            say("ffmpeg was not found: downloading it once (about 100 MB)…")
            _download(url, z, say)
            _extract(z, folder)
            z.unlink(missing_ok=True)
            _use(str(folder))
            if _works():
                return True
            last = "the downloaded ffmpeg does not run"
        except Exception as e:
            last = str(getattr(e, "reason", e))
        z.unlink(missing_ok=True)
    say(f"ffmpeg could not be set up by itself ({last}). Install it by hand (winget install ffmpeg), then restart AniSub.")
    return False


def start_check(urls: list[str] | None = None) -> threading.Thread:
    """Run ensure_ffmpeg in the background and keep `state` up to date for the page."""
    def run():
        def say(m):
            state["message"] = m
        with _lock:
            state.update(busy=True, ok=False, message="Checking ffmpeg…")
            ok = ensure_ffmpeg(say, urls)
            state.update(busy=False, ok=ok, message="" if ok else state["message"])
    t = threading.Thread(target=run, daemon=True, name="anisub-tools")
    t.start()
    return t


def ready() -> bool:
    """ffmpeg is usable right now (cheap: asks the check's result, or looks again when no check has run)."""
    return state["ok"] or (not state["busy"] and _works())


def add_cuda_dlls() -> list[str]:
    """pip's nvidia-cublas / nvidia-cudnn packages keep their DLLs/libs inside site-packages, where the speech engine
    does not look. Tell Python and the loader about them. Returns the folders added."""
    added = []
    for sp in {p for p in sys.path if p.endswith("site-packages")} | {str(Path(sys.prefix) / "Lib" / "site-packages")}:
        for pat in ("nvidia/*/bin", "nvidia/*/lib"):
            for d in glob.glob(os.path.join(sp, pat)):
                if os.path.isdir(d) and d not in added:
                    if IS_WIN and hasattr(os, "add_dll_directory"):
                        os.add_dll_directory(d)
                    os.environ["PATH" if IS_WIN else "LD_LIBRARY_PATH"] = d + os.pathsep + os.environ.get("PATH" if IS_WIN else "LD_LIBRARY_PATH", "")
                    added.append(d)
    return added
