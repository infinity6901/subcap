import io, os, shutil, stat, threading, zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from anisub import config, tools

FAKE = "#!/bin/sh\necho ffmpeg version fake\n"


def fake_bin(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for n in ("ffmpeg", "ffprobe"):
        f = folder / (n + tools.EXE)
        f.write_text(FAKE); f.chmod(f.stat().st_mode | stat.S_IEXEC)


@pytest.fixture()
def clean_path(monkeypatch, tmp_path):
    """A PATH with no ffmpeg on it, and an empty data folder."""
    empty = tmp_path / "empty"; empty.mkdir()
    monkeypatch.setenv("PATH", str(empty) + os.pathsep + "/bin" if False else str(empty))
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(tools, "_candidates", lambda: [str(tmp_path / "data" / "bin"), str(tmp_path / "somewhere")])
    return tmp_path


def test_found_on_the_path_needs_nothing(clean_path, monkeypatch):
    fake_bin(clean_path / "onpath"); monkeypatch.setenv("PATH", str(clean_path / "onpath"))
    msgs = []
    assert tools.ensure_ffmpeg(msgs.append) and msgs == []


def test_found_in_a_usual_place_even_when_the_path_has_not_caught_up(clean_path):
    fake_bin(clean_path / "somewhere")
    assert tools.ensure_ffmpeg() and str(clean_path / "somewhere") in os.environ["PATH"]


def test_one_of_the_two_programs_is_not_enough(clean_path):
    fake_bin(clean_path / "somewhere"); (clean_path / "somewhere" / ("ffprobe" + tools.EXE)).unlink()
    msgs = []
    assert not tools.ensure_ffmpeg(msgs.append) or tools.IS_WIN
    if not tools.IS_WIN:
        assert "apt install ffmpeg" in msgs[-1]                        # elsewhere than Windows it says how to install


def serve(payload: bytes, status=200):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(status); self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/ffmpeg.zip"


def make_zip(names):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n in names:
            z.writestr(n, FAKE)
    return b.getvalue()


def test_archive_extraction_keeps_only_the_two_programs_from_any_folder(clean_path):
    zp = clean_path / "a.zip"; zp.write_bytes(make_zip(["ffmpeg-7/bin/ffmpeg" + tools.EXE, "ffmpeg-7/bin/ffprobe" + tools.EXE, "ffmpeg-7/bin/ffplay" + tools.EXE, "ffmpeg-7/README.txt"]))
    tools._extract(zp, clean_path / "out")
    assert sorted(p.name for p in (clean_path / "out").iterdir()) == ["ffmpeg" + tools.EXE, "ffprobe" + tools.EXE]
    zp.write_bytes(make_zip(["x/ffmpeg" + tools.EXE]))
    with pytest.raises(OSError):
        tools._extract(zp, clean_path / "out2")


def test_download_on_windows_falls_back_to_the_next_address_and_reports_progress(clean_path, monkeypatch):
    monkeypatch.setattr(tools, "IS_WIN", True)
    bad, bad_url = serve(b"nope", status=404)
    good, good_url = serve(make_zip(["b/ffmpeg" + tools.EXE, "b/ffprobe" + tools.EXE]))
    msgs = []
    assert tools.ensure_ffmpeg(msgs.append, [bad_url, good_url])
    assert any("Downloading ffmpeg" in m for m in msgs) and tools._both(clean_path / "data" / "bin")
    assert not (clean_path / "data" / "bin" / "ffmpeg.zip").exists()
    bad.shutdown(); good.shutdown()


def test_download_failure_says_what_to_do(clean_path, monkeypatch):
    monkeypatch.setattr(tools, "IS_WIN", True)
    bad, url = serve(b"nope", status=500)
    msgs = []
    assert not tools.ensure_ffmpeg(msgs.append, [url]) and "winget install ffmpeg" in msgs[-1]
    bad.shutdown()


def test_background_check_updates_the_state_the_page_reads(clean_path):
    fake_bin(clean_path / "somewhere")
    tools.start_check().join(10)
    assert tools.state["ok"] and not tools.state["busy"] and tools.ready()


def test_nvidia_libraries_inside_site_packages_are_made_visible(tmp_path, monkeypatch):
    sp = tmp_path / "site-packages"; (sp / "nvidia" / "cublas" / "bin").mkdir(parents=True); (sp / "nvidia" / "cudnn" / "lib").mkdir(parents=True)
    monkeypatch.syspath_prepend(str(sp))
    got = tools.add_cuda_dlls()
    assert sorted(Path(g).parent.name for g in got) == ["cublas", "cudnn"]
