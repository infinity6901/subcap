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
    cu = translate.translate_ai(cues(7), settings(ai), {"glossary": "田中 = Tanaka", "notes": "School comedy"}, batch=3, context=2)
    assert [c["en"] for c in cu] == [f"EN(行{i})" for i in range(7)]
    assert len(ai.requests) == 3 and ai.requests[0]["_auth"] == "Bearer k"
    system = ai.requests[1]["messages"][0]["content"]
    assert "田中 = Tanaka" in system and "School comedy" in system and "Keep Japanese honorifics" in system
    second = ai.requests[1]["messages"][1]["content"]
    assert "行1 => EN(行1)" in second and "行2 => EN(行2)" in second and "行0 =>" not in second     # the 2 lines just before
    assert "3: 行3" in second and "5: 行5" in second and "6: 行6" not in second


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
        translate.translate_ai(cues(1), settings(ai, key=""))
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
