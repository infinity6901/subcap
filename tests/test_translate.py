import json, pytest
from anisub import translate, asr
from fakeai import FakeAI


@pytest.fixture()
def ai():
    translate._FAST = True
    f = FakeAI()
    yield f
    f.stop()


def settings(ai, key="k"):
    return {"base_url": ai.url, "ai_model": "m", "api_key": key, "keep_honorifics": True}


def cues(n):
    return [{"start": i, "end": i + 0.9, "ja": f"行{i}", "en": ""} for i in range(n)]


def test_translates_in_batches_with_context_and_the_glossary(ai):
    cu = translate.translate_ai(cues(7), settings(ai), {"glossary": "行4 = Row4", "notes": "School comedy"}, batch=3, context=2)
    assert [c["en"] for c in cu] == [f"EN(行{i})" if i != 4 else "EN(Row4)" for i in range(7)]
    assert len(ai.requests) == 4 and ai.requests[0]["_auth"] == "Bearer k"      # 3 batches + one strict retry for the missed name
    assert "STRICT" in ai.requests[-1]["messages"][0]["content"] or "STRICT" in ai.requests[-2]["messages"][0]["content"]
    system = ai.requests[1]["messages"][0]["content"]
    assert "行4 = Row4" in system and "School comedy" in system and "Keep Japanese honorifics" in system
    second = ai.requests[1]["messages"][1]["content"]
    assert "行1 => EN(行1)" in second and "行2 => EN(行2)" in second and "行0 =>" not in second     # the 2 lines just before
    assert "[TRANSLATE_0]行3[/" in second and "[TRANSLATE_2]行5[/" in second and "[CONTEXT]行6[/CONTEXT]" in second     # the next line is context only


def test_drop_honorifics_option_changes_the_instruction(ai):
    translate.translate_ai(cues(1), settings(ai), {"keep_honorifics": False})
    assert "Drop Japanese honorifics" in ai.requests[0]["messages"][0]["content"]


def test_accepts_a_reply_wrapped_in_a_code_fence_and_chatter(ai):
    ai.script.append(lambda b: ai.reply('Sure!\n```json\n[{"i": 0, "en": "Hi"}, {"i": 1, "en": "Bye"}]\n```'))
    cu = translate.translate_ai(cues(2), settings(ai))
    assert [c["en"] for c in cu] == ["Hi", "Bye"] and len(ai.requests) == 1


def test_asks_again_for_missing_lines_then_line_by_line(ai):
    ai.script.append(lambda b: ai.reply('[{"i": 0, "en": "A"}]'))                 # 1 and 2 missing
    ai.script.append(lambda b: ai.reply('[{"i": 1, "en": "B"}]'))                 # 2 still missing
    cu = translate.translate_ai(cues(3), settings(ai))
    assert [c["en"] for c in cu] == ["A", "B", "EN(行2)"] and len(ai.requests) == 3


def test_a_line_that_never_comes_back_stays_empty_not_an_error(ai):
    ai.script += [lambda b: ai.reply("I cannot help with that.")] * 3
    cu = translate.translate_ai(cues(1), settings(ai))
    assert cu[0]["en"] == ""


def test_retries_on_rate_limit_and_server_errors(ai):
    ai.script.append(lambda b: (429, {"error": "slow down"}, {"Retry-After": "0"}))
    ai.script.append(lambda b: (503, {"error": "busy"}, {}))
    cu = translate.translate_ai(cues(1), settings(ai))
    assert cu[0]["en"] == "EN(行0)" and len(ai.requests) == 3


def test_a_refused_key_stops_at_once_with_a_clear_message(ai):
    ai.script.append(lambda b: (401, {"error": "bad key"}, {}))
    with pytest.raises(translate.TranslateError, match="refused the key"):
        translate.translate_ai(cues(1), settings(ai))
    assert len(ai.requests) == 1


def test_no_key_and_unknown_model_have_their_own_messages(ai):
    with pytest.raises(translate.TranslateError, match="No AI service"):
        translate.translate_ai(cues(1), {**settings(ai, key=""), "base_url": "https://ai.example.com/v1"})
    ai.script.append(lambda b: (404, {"error": "no model"}, {}))
    with pytest.raises(translate.TranslateError, match="does not know"):
        translate.translate_ai(cues(1), settings(ai))


def test_unreachable_service_gives_up_with_a_message(ai):
    s = settings(ai); ai.stop()
    with pytest.raises(translate.TranslateError, match="could not be reached"):
        translate.translate_ai(cues(1), s)


def test_cues_without_japanese_are_left_alone_and_progress_reaches_one(ai):
    seen = []
    cu = [{"start": 0, "end": 1, "ja": "", "en": "kept"}, {"start": 1, "end": 2, "ja": "あ", "en": ""}]
    translate.translate_ai(cu, settings(ai), progress=lambda f, m="": seen.append(f))
    assert cu[0]["en"] == "kept" and cu[1]["en"] == "EN(あ)" and seen[-1] == 1.0


def test_glossary_parser_keeps_only_pairs():
    assert translate.parse_glossary("# names\n田中 = Tanaka\n\nnonsense\n魔王：Demon King") == "田中 = Tanaka\n魔王：Demon King"


def test_clean_drops_made_up_sign_offs_loops_and_junk_but_keeps_real_lines():
    segs = [dict(text="ご視聴ありがとうございました", logprob=-1.4, no_speech=0.1, compression=1.0),      # unsure + phantom: dropped
            dict(text="ご視聴ありがとうございました", logprob=-0.2, no_speech=0.1, compression=1.0),      # confident: a real line
            dict(text="ああああああああああ", logprob=-0.2, no_speech=0, compression=1.0),                 # junk
            *[dict(text="待って", logprob=-0.2, no_speech=0, compression=1.0)] * 4,                       # a loop
            dict(text="  ", logprob=0, no_speech=0, compression=1)]
    out = asr.clean(segs)
    assert [s["text"] for s in out] == ["ご視聴ありがとうございました", "待って", "待って", ]


def test_model_choice_follows_the_device_and_task():
    assert asr.Engine.pick({"device": "cpu", "asr_model": "auto"})[:2] == ("small", "cpu")
    assert asr.Engine.pick({"device": "cuda", "asr_model": "auto"}) == ("deepdml/faster-whisper-large-v3-turbo-ct2", "cuda", "int8_float16")
    assert asr.Engine.pick({"device": "cuda", "asr_model": "kotoba-tech/kotoba-whisper-v2.0-faster"}, "translate")[0] == "medium"
    assert asr.Engine.pick({"device": "cuda", "asr_model": "large-v3"}, "translate")[0] == "large-v3"


def test_tighten_uses_the_first_and_last_word_and_never_holds_a_line_longer_than_it_can_be_spoken():
    seg = {"start": 4.34, "end": 14.82, "text": "マジオイコリオス", "words": [(6.1, 6.6, "マジ"), (6.6, 7.4, "オイ"), (7.4, 12.0, "コリオス")]}
    t = asr.tighten(seg)
    assert t["start"] == 6.1 and 8.0 < t["end"] < 8.5                    # the last word was stretched over silence: shortened
    t2 = asr.tighten({"start": 4.34, "end": 14.82, "text": "マジオイコリオス", "words": []})
    assert t2["start"] == 4.34 and abs(t2["end"] - (4.34 + 1.0 + 0.4 * 8)) < 1e-6      # no words: only the speed limit
    ok = asr.tighten({"start": 0, "end": 2, "text": "こんにちは", "words": [(0.3, 1.5, "こんにちは")]})
    assert (ok["start"], ok["end"]) == (0.3, 1.5)


def test_clean_tightens_every_line():
    out = asr.clean([dict(text="なに", logprob=-0.2, no_speech=0, compression=1, start=0, end=9, words=[(5.0, 5.4, "なに")])])
    assert (out[0]["start"], out[0]["end"]) == (5.0, 5.4)


def test_requests_are_paced_and_slow_down_further_after_an_overload(ai, monkeypatch):
    monkeypatch.setattr(translate.config, "is_local", lambda url: False)     # the fake service is on this computer; pacing is for remote ones
    clock = {"t": 1000.0}; slept = []
    translate._now = lambda: clock["t"]
    translate._sleep = lambda s: (slept.append(round(s, 2)), clock.__setitem__("t", clock["t"] + s))
    translate._FAST = False
    translate.pacer.last, translate.pacer.factor = 0.0, 1.0
    try:
        s = {**settings(ai), "ai_rpm": 12}                                  # 12 a minute = one every 5 seconds
        translate.translate_ai(cues(3), s, batch=1)
        assert slept == [5.0, 5.0] and len(ai.requests) == 3                # the first goes at once, the others wait their turn
        slept.clear()
        ai.script.append(lambda b: (429, {"error": "slow"}, {"Retry-After": "0"}))
        translate.translate_ai(cues(1), s, batch=1)
        assert translate.pacer.factor > 1.0 and max(slept) >= 5.0           # after "slow down" the gap grows
        before = translate.pacer.factor
        translate.translate_ai(cues(2), s, batch=1)
        assert translate.pacer.factor < before                               # and eases back once requests succeed
    finally:
        translate._now, translate._sleep, translate._FAST = __import__("time").monotonic, __import__("time").sleep, True
        translate.pacer.last, translate.pacer.factor = 0.0, 1.0


def test_it_sends_few_large_requests(ai, monkeypatch):
    monkeypatch.setattr(translate.config, "is_local", lambda url: False)
    translate.translate_ai(cues(100), settings(ai))
    assert len(ai.requests) == 3                                            # 40 + 40 + 20 lines


def test_lines_that_already_have_english_are_not_sent_again(ai):
    cu = cues(4); cu[0]["en"] = "done"; cu[1]["en"] = "done too"
    translate.translate_ai(cu, settings(ai), batch=10)
    user = ai.requests[0]["messages"][1]["content"].split("Translate these lines:")[-1]
    assert "]行2[/" in user and "]行3[/" in user and "done" not in user and "行0" not in user and "行1" not in user
    assert [c["en"] for c in cu] == ["done", "done too", "EN(行2)", "EN(行3)"]
    translate.translate_ai(cu, settings(ai), only_missing=False, batch=10)          # "translate again" does everything
    assert cu[0]["en"] == "EN(行0)"


def test_giving_up_after_overload_is_marked_transient_and_a_daily_limit_is_not(ai):
    ai.script += [lambda b: (503, {"error": "busy"}, {})] * 4
    with pytest.raises(translate.TranslateError) as e:
        translate.translate_ai(cues(1), settings(ai))
    assert e.value.transient
    ai.script.append(lambda b: (429, {"error": {"message": "Quota exceeded for metric ... PerDay"}}, {}))
    with pytest.raises(translate.TranslateError, match="allowance is used up") as e2:
        translate.translate_ai(cues(1), settings(ai))
    assert not e2.value.transient


def test_progress_after_a_failure_is_kept_in_the_cues(ai):
    ai.script.append(lambda b: ai.default(b))                                # the first batch works
    ai.script += [lambda b: (503, {"error": "busy"}, {})] * 4                # then the service falls over
    cu = cues(4)
    with pytest.raises(translate.TranslateError):
        translate.translate_ai(cu, settings(ai), batch=2)
    assert [c["en"] for c in cu] == ["EN(行0)", "EN(行1)", "", ""]


def test_the_offline_english_model_can_be_chosen_separately_from_the_listening_model():
    s = {"device": "cuda", "asr_model": "deepdml/faster-whisper-large-v3-turbo-ct2", "offline_model": "large-v2"}
    assert asr.Engine.pick(s, "translate")[0] == "large-v2" and asr.Engine.pick(s)[0] == "deepdml/faster-whisper-large-v3-turbo-ct2"
    assert asr.Engine.pick({**s, "offline_model": "my-org/my-whisper-ct2"}, "translate")[0] == "my-org/my-whisper-ct2"       # any name or folder
    assert asr.Engine.pick({**s, "offline_model": "auto"}, "translate")[0] == "medium"
    assert asr.Engine.pick({"device": "cuda", "asr_model": "large-v3", "offline_model": "auto"}, "translate")[0] == "large-v3"   # reuse a capable one
    assert asr.Engine.pick({"device": "cpu", "offline_model": " "}, "translate")[0] == "small"


def test_which_whispers_can_translate():
    assert all(asr.can_translate(m) for m in ("medium", "large-v3", "large-v2", "small", "Systran/faster-whisper-large-v3", r"C:\models\my-whisper"))
    assert not any(asr.can_translate(m) for m in ("deepdml/faster-whisper-large-v3-turbo-ct2", "Systran/faster-distil-whisper-large-v3",
                                                  "kotoba-tech/kotoba-whisper-v2.0-faster", "small.en", "Systran/faster-whisper-small.en"))


def test_ollama_model_is_downloaded_when_missing(monkeypatch):
    import http.server, threading, json as _j
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            seen.append("tags"); b = _j.dumps({"models": [{"name": "other:1b"}]}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(b)
        def do_POST(self):
            n = int(self.headers["Content-Length"]); seen.append(_j.loads(self.rfile.read(n))["model"])
            self.send_response(200); self.end_headers()
            for c in (10, 100):
                self.wfile.write((_j.dumps({"status": "pulling", "total": 100, "completed": c}) + "\n").encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    msgs = []
    s = {"provider": "ollama", "base_url": f"http://127.0.0.1:{srv.server_address[1]}/v1", "ai_model": "translategemma:4b"}
    translate.ensure_local_model(s, lambda f, m="": msgs.append(m))
    srv.shutdown(); srv.server_close()
    assert seen == ["tags", "translategemma:4b"] and any("100%" in m for m in msgs)
    translate.ensure_local_model({**s, "provider": "gemini", "base_url": "http://127.0.0.1:9/v1"})     # other services: nothing


def test_ollama_not_running_says_so():
    with pytest.raises(translate.TranslateError, match="Ollama is not running"):
        translate.ensure_local_model({"provider": "ollama", "base_url": "http://127.0.0.1:9/v1", "ai_model": "x"})
