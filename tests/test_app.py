import json, os, subprocess, threading, time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from anisub import asr, config, jobs, media, server, subs, translate
from fakeai import FakeAI

translate._FAST = True


class FakeEngine:
    """Stands in for the speech model: returns fixed lines, and remembers what it was asked."""
    def __init__(self):
        self.last = None
        self.calls, self.gate, self.heard = [], None, threading.Event()
        self.gate_tr, self.heard_tr = None, threading.Event()
    def unload(self):
        self.unloaded = getattr(self, 'unloaded', 0) + 1

    def transcribe(self, audio, task="transcribe", progress=lambda f, m="": None, settings=None, on_segments=None):
        assert Path(audio).exists()
        self.calls.append(task)
        self.last = {"model": getattr(self, "really", "large-v3"), "wanted": "large-v3", "device": "cuda"}
        progress(0.5)
        if on_segments and task == "transcribe":                 # the first line is heard; then the engine is held up here
            on_segments([dict(start=1.0, end=3.0, text="こんにちは。", logprob=-0.2, no_speech=0, compression=1)])
            self.heard.set()
        if self.gate:
            self.gate.wait(10); progress(0.6)
        if on_segments and task == "translate":                  # the first English line is heard; then held up here
            on_segments([dict(start=1.0, end=3.0, text="Hello there.", logprob=-0.2, no_speech=0, compression=1)])
            self.heard_tr.set()
            if self.gate_tr:
                self.gate_tr.wait(10)
        if task == "translate" and getattr(self, "en_override", None):
            return self.en_override
        if task == "translate":
            return [dict(start=1.0, end=3.0, text="Hello there.", logprob=-0.2, no_speech=0, compression=1),
                    dict(start=4.0, end=6.0, text="What?", logprob=-0.2, no_speech=0, compression=1)]
        return [dict(start=1.0, end=3.0, text="こんにちは。", logprob=-0.2, no_speech=0, compression=1),
                dict(start=4.0, end=6.0, text="なに？", logprob=-0.2, no_speech=0, compression=1),
                dict(start=7.0, end=7.2, text="ご視聴ありがとうございました", logprob=-1.5, no_speech=0.2, compression=1)]


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "ep01.mkv"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=10:d=9", "-f", "lavfi", "-i", "sine=f=440:d=9",
                    "-f", "lavfi", "-i", "sine=f=880:d=9", "-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-c:a", "aac",
                    "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=jpn", str(p)], check=True)
    return p


@pytest.fixture()
def env():
    eng, ai = FakeEngine(), FakeAI()
    asr.set_engine(eng)
    config.save({"provider": "custom", "base_url": ai.url, "ai_model": "m", "api_key": "secret-key"})
    jobs.load_all()
    c = TestClient(server.app)
    yield c, eng, ai
    asr.set_engine(None); ai.stop()
    for j in jobs.listing():
        jobs.delete(j["id"])


def wait(c, jid, until=("done", "error", "cancelled"), t=20):
    end = time.time() + t
    while time.time() < end:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in until:
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish: " + json.dumps(j))


def start(c, video, **kw):
    r = c.post("/api/jobs", data={"path": str(video), **kw})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_status_and_settings_never_give_the_key_back(env):
    c, _, _ = env
    s = c.get("/api/status").json()
    assert s["ffmpeg"] and s["settings"]["has_key"] and s["settings"]["api_key"] == ""
    c.post("/api/settings", json={"max_chars": 20, "api_key": ""})                 # empty key means "unchanged"
    assert config.load()["api_key"] == "secret-key" and config.load()["max_chars"] == 20
    assert (os.stat(config.SETTINGS_FILE).st_mode & 0o077) == 0 or os.name == "nt"  # readable by its owner only
    c.post("/api/settings", json={"max_chars": 28})


def test_both_with_ai_makes_japanese_and_english_and_drops_made_up_lines(env, video):
    c, eng, ai = env
    j = wait(c, start(c, video, mode="both", translator="ai", glossary="こんにちは = Hello\n田中 = Tanaka"))
    assert j["status"] == "done" and eng.calls == ["transcribe"]
    assert [(x["ja"], x["en"]) for x in j["cues"]] == [("こんにちは。", "EN(Hello。)"), ("なに？", "EN(なに？)")]   # the made-up sign-off is gone; a name left in Japanese is swapped
    sys0 = ai.requests[0]["messages"][0]["content"]
    assert "こんにちは = Hello" in sys0 and "田中" not in sys0          # only the entries the lines can use are sent
    srt = c.get(f"/api/jobs/{j['id']}/download?fmt=srt").text
    assert srt.lstrip("﻿").startswith("1\n00:00:01,000 --> 00:00:03,000\nEN(Hello。)\nこんにちは。")
    assert "Style: Second" in c.get(f"/api/jobs/{j['id']}/download?fmt=ass").text
    r = c.get(f"/api/jobs/{j['id']}/download?fmt=srt&mode=ja")
    assert "EN(" not in r.text and "ep01.ja.srt" in r.headers["content-disposition"]
    assert c.get(f"/api/jobs/{j['id']}/download?fmt=vtt&mode=en").text.startswith("WEBVTT")


def test_japanese_only_never_calls_the_ai(env, video):
    c, eng, ai = env
    j = wait(c, start(c, video, mode="ja"))
    assert j["status"] == "done" and not ai.requests and all(x["en"] == "" for x in j["cues"])


def test_offline_english_only_is_one_pass_with_whispers_translate_task(env, video):
    c, eng, ai = env
    config.save({"api_key": ""}); os.environ["ANISUB_API_KEY"] = ""
    j = wait(c, start(c, video, mode="en", translator="offline"))
    assert eng.calls == ["translate"] and not ai.requests
    assert [(x["ja"], x["en"]) for x in j["cues"]] == [("", "Hello there."), ("", "What?")]


def test_offline_both_listens_twice_and_lays_english_over_the_japanese_by_time(env, video):
    c, eng, ai = env
    j = wait(c, start(c, video, mode="both", translator="offline"))
    assert eng.calls == ["transcribe", "translate"] and not ai.requests
    assert [(x["ja"], x["en"]) for x in j["cues"]] == [("こんにちは。", "Hello there."), ("なに？", "What?")]


def test_ai_mode_without_a_key_is_refused_up_front(env, video):
    c, _, _ = env
    config.save({"provider": "custom"}); (config.SETTINGS_FILE).write_text(json.dumps({**config.load(), "api_key": "", "base_url": "https://ai.example.com/v1"}))
    r = c.post("/api/jobs", data={"path": str(video), "mode": "both", "translator": "ai"})
    assert r.status_code == 400 and "key" in r.json()["detail"]
    assert c.post("/api/jobs", data={"path": str(video), "mode": "ja"}).status_code == 200      # Japanese only needs none


def test_a_bad_key_ends_the_job_with_the_services_reason(env, video):
    c, _, ai = env
    ai.script.append(lambda b: (401, {"error": "bad"}, {}))
    j = wait(c, start(c, video, mode="en", translator="ai"))
    assert j["status"] == "error" and "refused the key" in j["message"]


def test_files_that_are_not_media_fail_clearly(env, tmp_path):
    c, _, _ = env
    bad = tmp_path / "x.mkv"; bad.write_text("not a video")
    j = wait(c, start(c, bad, mode="ja"))
    assert j["status"] == "error" and "could not be read" in j["message"]
    assert c.post("/api/jobs", data={"path": str(tmp_path / "x.txt")}).status_code == 400
    assert c.post("/api/jobs", data={"path": str(tmp_path / "missing.mkv")}).status_code == 400
    assert c.post("/api/jobs", data={"mode": "ja"}).status_code == 400


def test_upload_is_kept_with_its_job_and_removed_with_it(env, video):
    c, _, _ = env
    with video.open("rb") as f:
        r = c.post("/api/jobs", files={"file": ("My Show - 01.mkv", f)}, data={"mode": "ja"})
    jid = r.json()["id"]; j = wait(c, jid)
    stored = Path(j["source"])
    assert j["status"] == "done" and stored.is_file() and config.JOBS in stored.parents
    assert c.get(f"/api/jobs/{jid}/video").status_code == 200
    assert c.get(f"/api/jobs/{jid}/video", headers={"Range": "bytes=0-99"}).status_code == 206
    c.delete(f"/api/jobs/{jid}")
    assert not stored.exists() and c.get(f"/api/jobs/{jid}").status_code == 404
    with video.open("rb") as f:
        assert c.post("/api/jobs", files={"file": ("a.exe", f)}, data={"mode": "ja"}).status_code == 400


def test_removing_a_job_started_from_a_path_never_touches_the_original(env, video):
    c, _, _ = env
    jid = start(c, video, mode="ja"); wait(c, jid)
    c.delete(f"/api/jobs/{jid}")
    assert video.is_file()


def test_edits_are_saved_cleaned_and_kept_across_a_restart(env, video):
    c, _, _ = env
    jid = start(c, video, mode="ja"); wait(c, jid)
    saved = c.put(f"/api/jobs/{jid}/cues", json=[{"start": 5, "end": 6, "ja": " 二 ", "en": "Two"}, {"start": 1, "end": 2, "ja": "一"}, {"start": 3, "end": 3, "ja": "bad"}, {"x": 1}]).json()
    assert [(x["start"], x["ja"], x["en"]) for x in saved] == [(1.0, "一", ""), (5.0, "二", "Two")]
    jobs.load_all()
    assert c.get(f"/api/jobs/{jid}").json()["cues"] == saved
    assert c.put(f"/api/jobs/{jid}/cues", json={"a": 1}).status_code == 400


def test_translate_again_keeps_the_japanese_and_uses_the_new_glossary(env, video):
    c, eng, ai = env
    jid = start(c, video, mode="ja"); wait(c, jid)
    assert eng.calls == ["transcribe"]
    r = c.post(f"/api/jobs/{jid}/retranslate", json={"mode": "both", "translator": "ai", "glossary": "なに = What"})
    assert r.status_code == 200
    j = wait(c, jid)
    assert j["status"] == "done" and eng.calls == ["transcribe"]                      # it did not listen again
    assert [x["en"] for x in j["cues"]] == ["EN(こんにちは。)", "EN(What？)"] and "なに = What" in ai.requests[0]["messages"][0]["content"]
    assert j["mode"] == "both"


def test_a_running_job_can_be_stopped_and_cannot_be_translated_again(env, video):
    c, eng, _ = env
    eng.gate = threading.Event()
    jid = start(c, video, mode="ja")
    for _ in range(100):
        if c.get(f"/api/jobs/{jid}").json()["status"] == "running":
            break
        time.sleep(0.05)
    assert c.post(f"/api/jobs/{jid}/retranslate", json={}).status_code == 409
    assert c.post(f"/api/jobs/{jid}/cancel").json()["ok"]
    eng.gate.set()
    assert wait(c, jid)["status"] == "cancelled"


def test_the_japanese_track_is_listened_to_by_default(env, video):
    info = media.probe(video)
    assert [a["lang"] for a in info["audio"]] == ["eng", "jpn"]
    assert media.pick_audio(info) == info["audio"][1]["index"]
    assert media.pick_audio(info, info["audio"][0]["index"]) == info["audio"][0]["index"]
    assert media.pick_audio({"audio": [{"index": 3, "lang": "", "title": "", "channels": 2}]}) == 3 and media.pick_audio({"audio": []}) is None


def test_soft_export_adds_labelled_subtitle_tracks_without_recoding(env, video):
    c, _, _ = env
    jid = start(c, video, mode="both"); wait(c, jid)
    r = c.post(f"/api/jobs/{jid}/export-video", json={"how": "soft", "mode": "both"})
    assert r.status_code == 200
    out = Path(config.JOBS / jid / "export" / "ep01.subbed.mkv")
    d = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)], capture_output=True, text=True).stdout)
    subs_ = [s for s in d["streams"] if s["codec_type"] == "subtitle"]
    assert [s["tags"]["language"] for s in subs_] == ["jpn", "eng"] and [s["codec_name"] for s in d["streams"] if s["codec_type"] == "video"] == ["h264"]


def test_burn_in_makes_a_video_with_the_subtitles_drawn(env, video):
    if b"libass" not in subprocess.run(["ffmpeg", "-version"], capture_output=True).stdout:
        pytest.skip("this ffmpeg has no libass")
    c, _, _ = env
    jid = start(c, video, mode="both"); wait(c, jid)
    r = c.post(f"/api/jobs/{jid}/export-video", json={"how": "burn", "mode": "en"})
    assert r.status_code == 200 and len(r.content) > 1000


def test_the_page_is_served(env):
    c, _, _ = env
    r = c.get("/")
    assert r.status_code == 200 and "AniSub" in r.text


def test_the_port_skips_ones_that_are_busy():
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(); busy = s.getsockname()[1]
    try:
        assert server.free_port("127.0.0.1", start=busy, tries=3) != busy
    finally:
        s.close()


def test_lines_can_be_read_while_the_episode_is_still_being_made(env, video, monkeypatch):
    c, eng, _ = env
    eng.gate = threading.Event()
    jid = start(c, video, mode="ja")
    assert eng.heard.wait(10)
    for _ in range(100):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["cues"]:
            break
        time.sleep(0.05)
    assert j["status"] == "running" and [x["ja"] for x in j["cues"]] == ["こんにちは。"] and j["rev"] >= 1
    eng.gate.set()
    done = wait(c, jid)
    assert len(done["cues"]) == 2 and done["rev"] > j["rev"]


def test_english_arrives_batch_by_batch_while_translating(env, video):
    c, eng, ai = env
    seen = []
    orig = jobs._publish
    jobs._publish = lambda jid, cu: (seen.append([x["en"] for x in cu]), orig(jid, cu))[1]
    try:
        wait(c, start(c, video, mode="both", translator="ai"))
    finally:
        jobs._publish = orig
    assert seen[-1] == ["EN(こんにちは。)", "EN(なに？)"] and ["", ""] in seen                  # first the Japanese alone, then the English


@pytest.fixture()
def quick(env):
    """One line per AI request, no waiting between attempts."""
    config.save({"ai_batch": 1})
    old = jobs.AUTO_RETRY[:], jobs._NOWAIT
    jobs._NOWAIT = True
    yield
    jobs.AUTO_RETRY[:] = old[0]; jobs._NOWAIT = old[1]; config.save({"ai_batch": 40})


def busy(n):
    return [lambda b: (503, {"error": "busy"}, {})] * n


def asked_for(ai, text):
    return sum(1 for r in ai.requests if f"]{text}[/TRANSLATE" in r["messages"][1]["content"].split("Translate these lines:")[-1])


def test_a_busy_service_makes_the_job_wait_and_carry_on_from_the_line_where_it_stopped(env, quick, video):
    c, _, ai = env
    jobs.AUTO_RETRY[:] = [0, 0]
    ai.script.append(lambda b: ai.default(b))              # line 1 works, then the service is overloaded for one whole attempt
    ai.script += busy(4)
    j = wait(c, start(c, video, mode="both", translator="ai"))
    assert j["status"] == "done" and [x["en"] for x in j["cues"]] == ["EN(こんにちは。)", "EN(なに？)"] and j["pending"] == 0
    assert asked_for(ai, "こんにちは。") == 1               # the first line was not asked for again


def test_when_the_service_stays_busy_the_job_stops_with_what_it_has_and_can_be_resumed(env, quick, video):
    c, _, ai = env
    jobs.AUTO_RETRY[:] = [0]
    ai.script.append(lambda b: ai.default(b))
    ai.script += busy(8)                                    # two attempts, both fail
    j = wait(c, start(c, video, mode="both", translator="ai"))
    assert j["status"] == "error" and "Resume" in j["message"] and j["listened"] and j["pending"] == 1
    assert [x["en"] for x in j["cues"]] == ["EN(こんにちは。)", ""]
    n = len(ai.requests)
    assert c.post(f"/api/jobs/{j['id']}/resume").status_code == 200
    done = wait(c, j["id"])
    assert done["status"] == "done" and done["pending"] == 0 and [x["en"] for x in done["cues"]][1] == "EN(なに？)"
    assert len(ai.requests) == n + 1                        # only the missing line was sent


def test_a_daily_limit_does_not_keep_retrying(env, quick, video):
    c, _, ai = env
    jobs.AUTO_RETRY[:] = [0, 0, 0]
    ai.script.append(lambda b: (429, {"error": {"message": "limit PerDay"}}, {}))
    j = wait(c, start(c, video, mode="en", translator="ai"))
    assert j["status"] == "error" and "allowance" in j["message"] and len(ai.requests) == 1


def test_stopping_a_job_that_is_waiting_for_the_service_works_at_once(env, quick, video, monkeypatch):
    c, _, ai = env
    monkeypatch.setattr(jobs, "_NOWAIT", False)
    jobs.AUTO_RETRY[:] = [30]
    ai.script += busy(4)
    jid = start(c, video, mode="en", translator="ai")
    for _ in range(200):
        if "busy" in c.get(f"/api/jobs/{jid}").json()["message"]:
            break
        time.sleep(0.05)
    assert "in 0:" in c.get(f"/api/jobs/{jid}").json()["message"]
    c.post(f"/api/jobs/{jid}/cancel")
    assert wait(c, jid, t=10)["status"] == "cancelled"


def test_resume_is_refused_when_there_is_nothing_to_resume(env, video):
    c, _, _ = env
    jid = start(c, video, mode="ja"); wait(c, jid)
    assert c.post(f"/api/jobs/{jid}/resume").status_code == 409
    assert c.post("/api/jobs/nope/resume").status_code == 404


def test_an_offline_model_that_cannot_translate_is_refused_up_front_and_a_custom_one_is_accepted(env, video):
    c, eng, _ = env
    config.save({"offline_model": "deepdml/faster-whisper-large-v3-turbo-ct2"})
    r = c.post("/api/jobs", data={"path": str(video), "mode": "en", "translator": "offline"})
    assert r.status_code == 400 and "cannot translate" in r.json()["detail"]
    assert c.post("/api/jobs", data={"path": str(video), "mode": "ja", "translator": "offline"}).status_code == 200     # Japanese only does not need it
    config.save({"offline_model": "  my-org/my-whisper-ct2  "})
    s = c.get("/api/status").json()
    assert s["offline_model"] == "my-org/my-whisper-ct2" and "medium" in s["translate_models"] and s["settings"]["offline_model"] == "my-org/my-whisper-ct2"
    j = wait(c, start(c, video, mode="en", translator="offline"))
    assert j["status"] == "done"
    config.save({"offline_model": "auto"})


def _read_while_running(c, jid, want):
    for _ in range(200):
        j = c.get(f"/api/jobs/{jid}").json()
        if want(j):
            return j
        time.sleep(0.05)
    raise AssertionError("never showed: " + json.dumps(j, ensure_ascii=False)[:400])


def test_offline_english_shows_up_line_by_line_next_to_the_japanese(env, video):
    c, eng, _ = env
    eng.gate_tr = threading.Event()
    jid = start(c, video, mode="both", translator="offline")
    assert eng.heard_tr.wait(10)
    j = _read_while_running(c, jid, lambda j: any(x["en"] for x in j["cues"]))
    assert j["status"] == "running" and [(x["ja"], x["en"]) for x in j["cues"]] == [("こんにちは。", "Hello there."), ("なに？", "")]
    eng.gate_tr.set()
    assert [x["en"] for x in wait(c, jid)["cues"]] == ["Hello there.", "What?"]


def test_english_only_offline_also_shows_lines_as_they_come(env, video):
    c, eng, _ = env
    config.save({"api_key": ""}); os.environ["ANISUB_API_KEY"] = ""
    eng.gate_tr = threading.Event()
    jid = start(c, video, mode="en", translator="offline")
    assert eng.heard_tr.wait(10)
    j = _read_while_running(c, jid, lambda j: j["cues"])
    assert j["status"] == "running" and [(x["ja"], x["en"]) for x in j["cues"]] == [("", "Hello there.")]
    eng.gate_tr.set()
    assert len(wait(c, jid)["cues"]) == 2


def test_a_local_ai_server_needs_no_key(env, video):
    c, _, ai = env
    assert config.is_local("http://localhost:11434/v1") and config.is_local("http://127.0.0.1:1234/v1")
    assert not config.is_local("https://localhost.evil.com/v1")
    config.save({"provider": "ollama"})
    s = config.load(); s["api_key"] = ""
    assert s["base_url"] == "http://localhost:11434/v1" and config.ai_ready(s)
    assert not config.ai_ready({**s, "base_url": "https://api.example.com/v1"})


def test_the_listening_model_is_let_go_before_the_ai_translates(env, video):
    c, eng, _ = env
    wait(c, start(c, video, mode="both", translator="ai"))
    assert getattr(eng, "unloaded", 0) == 1


def test_names_endpoint_lists_names_with_spellings(env, video):
    c, _, _ = env
    jid = start(c, video, mode="ja")
    wait(c, jid)
    r = c.post(f"/api/jobs/{jid}/names")
    assert r.status_code == 200 and isinstance(r.json()["names"], list)
    assert c.post("/api/jobs/nope/names").status_code == 404


def test_it_stops_after_listening_so_the_names_can_be_checked(env, video, monkeypatch):
    c, eng, ai = env
    from anisub import names, jobs as jb
    monkeypatch.setattr(names, "find", lambda cu: [{"ja": "田中", "count": 3, "example": "田中さん"}])
    monkeypatch.setattr(names, "suggest", lambda cands, s: [{**x, "en": "Tanaka"} for x in cands])
    jid = start(c, video, mode="both", translator="ai", review="1", glossary="魔王 = Demon King")
    j = wait(c, jid, until=("review", "done", "error"))
    assert j["status"] == "review" and j["options"]["glossary"] == "魔王 = Demon King\n田中 = Tanaka"
    assert not ai.requests and [x["ja"] for x in c.get(f"/api/jobs/{jid}").json()["cues"]] == ["こんにちは。", "なに？"]
    calls = len(eng.calls)
    r = c.post(f"/api/jobs/{jid}/retranslate", json={"glossary": "なに = Whatever", "translator": "ai", "mode": "both"})
    assert r.status_code == 200
    j = wait(c, jid)
    assert j["status"] == "done" and all(x["en"] for x in c.get(f"/api/jobs/{jid}").json()["cues"])
    assert len(eng.calls) == calls and any("Whatever" in str(r_) for r_ in ai.requests)     # not listened to again; the edit was sent


def test_no_pause_for_japanese_only_or_offline(env, video):
    c, _, _ = env
    for kw in ({"mode": "ja"}, {"mode": "both", "translator": "offline"}):
        assert wait(c, start(c, video, review="1", **kw))["status"] == "done"


def test_ass_download_takes_a_look_and_settings_accept_the_ai_style(env, video):
    c, _, _ = env
    j = wait(c, start(c, video, mode="both", translator="ai"))
    r = c.get(f"/api/jobs/{j['id']}/download?fmt=ass&mode=both&style=anime")
    assert r.status_code == 200 and "&H009C4F1B" in r.content.decode("utf-8-sig")
    assert c.post("/api/settings", json={"ai_style": "gemma"}).json()["ai_style"] == "gemma"
    assert c.post("/api/settings", json={"ai_style": "bogus"}).json()["ai_style"] == "gemma"        # unknown values are ignored
    c.post("/api/settings", json={"ai_style": "auto"})


def test_resume_on_an_offline_job_reuses_the_english_and_fills_only_the_gaps_with_the_ai(env, video):
    c, eng, ai = env
    eng.en_override = [dict(start=0.5, end=6.5, text="Okay.", logprob=-0.2, no_speech=0, compression=1)]      # one word over two lines
    j = wait(c, start(c, video, mode="both", translator="offline"))
    assert j["status"] == "done" and j["pending"] == 1 and "did not translate 1 lines" in j["message"] and eng.calls == ["transcribe", "translate"]
    assert c.post(f"/api/jobs/{j['id']}/resume").status_code == 200
    j = wait(c, j["id"])
    assert eng.calls == ["transcribe", "translate"]                            # it did not listen again
    assert j["pending"] == 0 and [x["en"] for x in j["cues"]] == ["Okay.", "EN(なに？)"]
    assert asked_for(ai, "なに？") == 1 and asked_for(ai, "こんにちは。") == 0   # only the missing line was sent


def test_resume_without_an_ai_does_not_start_over(env, video):
    c, eng, _ = env
    eng.en_override = [dict(start=0.5, end=6.5, text="Okay.", logprob=-0.2, no_speech=0, compression=1)]
    j = wait(c, start(c, video, mode="both", translator="offline"))
    (config.SETTINGS_FILE).write_text(json.dumps({**config.load(), "api_key": "", "base_url": "https://ai.example.com/v1"}))
    c.post(f"/api/jobs/{j['id']}/resume")
    j = wait(c, j["id"])
    assert eng.calls == ["transcribe", "translate"] and j["pending"] == 1 and "Set up an AI" in j["message"]


def test_the_finished_job_says_which_model_really_did_the_work(env, video):
    c, eng, _ = env
    eng.really = "medium"                                        # the card was too small: the engine stepped down
    j = wait(c, start(c, video, mode="both", translator="offline"))
    assert "Listened with medium (not large-v3: it did not fit this video card)" in j["message"]
    assert "English by medium (not large-v3: it did not fit this video card)" in j["message"]
    eng.really = "large-v3"
    j = wait(c, start(c, video, mode="both", translator="ai"))
    assert j["message"].startswith("Listened with large-v3. English by ") and "did not fit" not in j["message"]
