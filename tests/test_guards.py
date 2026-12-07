import json, re

import pytest

from anisub import glossary, tags, translate
from fakeai import FakeAI

T = lambda *xs: "\n".join(f"[TRANSLATE_{i}]{x}[/TRANSLATE_{i}]" for i, x in enumerate(xs))


def test_extract_places_each_line_by_its_number_even_out_of_order():
    assert tags.extract("[TRANSLATE_1]B[/TRANSLATE_1]\n[TRANSLATE_0]A[/TRANSLATE_0]", 2) == ["A", "B"]


def test_numbering_from_one_rejects_the_whole_answer():
    assert tags.extract("[TRANSLATE_1]A[/TRANSLATE_1][TRANSLATE_2]B[/TRANSLATE_2]", 2) == ["", ""]


def test_a_sentence_stuffed_into_one_tag_is_not_trusted():
    out = tags.extract(T("Where is Tanaka going?", "", "Fine."), 3, ["どこ", "へ", "いい"])
    assert out == ["", "", "Fine."]                       # line 0 held the merged sentence: both are asked for again


def test_a_copied_neighbour_is_dropped_but_a_real_untranslatable_stays():
    src = ["行A", "行B"]
    assert tags.extract(T("行B", "ok"), 2, src, src + ["次"]) == ["", "ok"]
    assert tags.extract(T("123", "ok"), 2, ["123", "行B"]) == ["123", "ok"]


def test_chat_without_tags_gives_nothing():
    assert tags.extract("Sure! Here you go: Hello", 1) == [""]


def test_adjacent_identical_english_for_different_japanese_is_flagged():
    assert tags.adjacent_duplicates(["Yes.", "Yes.", "No."], ["うん", "はい", "いや"]) == [0, 1]
    assert tags.adjacent_duplicates(["Yes.", "Yes."], ["はい", "はい"]) == []          # the same line twice is a true repeat


def test_glossary_parse_filter_check_and_leak():
    terms = glossary.parse("# c\n田中 = Tanaka\nユキ＝Yuki\nbad line\n")
    assert terms == [("田中", "Tanaka"), ("ユキ", "Yuki")]
    assert glossary.relevant(terms, "田中さん、来て") == [("田中", "Tanaka")]
    assert glossary.violations("田中さんは？", "Where is Tanako?", terms) == [("田中", "Tanaka")]
    assert glossary.violations("田中さんは？", "Where is Tanaka-san?", terms) == []
    assert glossary.leak("Hi 田中-san", terms) == "Hi Tanaka-san"


@pytest.fixture
def ai():
    s = FakeAI(); translate._FAST = True
    yield s
    s.stop(); translate._FAST = False


def cues(n):
    return [{"start": i, "end": i + 1, "ja": f"行{i}", "en": ""} for i in range(n)]


def settings(ai, **kw):
    return {"base_url": ai.url, "api_key": "k", "ai_model": "m", "ai_rpm": 600, "ai_batch": 40, "keep_honorifics": True, **kw}


def test_merged_neighbours_are_asked_again_one_by_one(ai):
    ai.script.append(lambda b: ai.reply(T("Same.", "Same.", "Third.")))              # lines 0 and 1 came back identical
    cu = translate.translate_ai(cues(3), settings(ai))
    assert [c["en"] for c in cu] == ["EN(行0)", "EN(行1)", "Third."] and len(ai.requests) == 3


def test_a_name_the_model_missed_gets_one_strict_retry(ai):
    ai.script.append(lambda b: ai.reply(T("Where is Tanako?")))
    ai.script.append(lambda b: ai.reply(T("Where is Tanaka?")))
    cu = [{"start": 0, "end": 1, "ja": "田中は？", "en": ""}]
    translate.translate_ai(cu, settings(ai), {"glossary": "田中 = Tanaka"})
    assert cu[0]["en"] == "Where is Tanaka?" and "STRICT" in ai.requests[1]["messages"][0]["content"]
    assert "STRICT" not in ai.requests[0]["messages"][0]["content"]


def test_local_services_get_small_batches_and_the_next_lines_as_context(ai):
    translate.translate_ai(cues(25), settings(ai))                                    # the fake is on this computer
    assert len(ai.requests) == 3 and "[CONTEXT]行10[/CONTEXT]" in ai.requests[0]["messages"][1]["content"]


# ---- TranslateGemma ------------------------------------------------------------------------------------------------

class Raw:
    """A local server that answers /api/generate (Ollama) and /v1/completions."""
    def __init__(self):
        import http.server, threading
        self.seen = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); outer.seen.append((self.path, b))
                text = re.search(r"into English:\n\n\n(.*?)<end_of_turn>", b["prompt"], re.S).group(1)
                out = f"EN({text})\nsynonym"
                data = json.dumps({"response": out} if self.path == "/api/generate" else {"choices": [{"text": out}]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.root = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def stop(self):
        self.srv.shutdown(); self.srv.server_close()


def test_style_is_picked_from_the_model_name():
    assert translate.style_of({"ai_model": "translategemma:4b"}) == "gemma"
    assert translate.style_of({"ai_model": "qwen2.5:7b"}) == "chat"
    assert translate.style_of({"ai_model": "translategemma:4b", "ai_style": "chat"}) == "chat"


def test_gemma_via_ollama_uses_raw_generate_one_line_at_a_time_and_keeps_the_first_line_only():
    raw = Raw()
    try:
        s = {"provider": "ollama", "base_url": raw.root + "/v1", "api_key": "", "ai_model": "translategemma:4b"}
        cu = cues(3)
        translate.translate_ai(cu, s, {"glossary": "行1 = Row1"})
        assert [c["en"] for c in cu] == ["EN(行0)", "EN(Row1)", "EN(行2)"]            # first line only; the name swapped in after
        assert [p for p, _ in raw.seen] == ["/api/generate"] * 3
        b = raw.seen[0][1]
        assert b["raw"] is True and b["options"]["temperature"] == 0 and b["options"]["stop"] == ["<end_of_turn>"] and b["prompt"].startswith("<start_of_turn>user")
    finally:
        raw.stop()


def test_gemma_elsewhere_uses_the_completions_endpoint():
    raw = Raw()
    try:
        s = {"provider": "custom", "base_url": raw.root + "/v1", "api_key": "", "ai_model": "translategemma"}
        cu = cues(1)
        translate.translate_ai(cu, s)
        assert raw.seen[0][0] == "/v1/completions" and raw.seen[0][1]["prompt"].startswith("<bos><start_of_turn>user") and cu[0]["en"] == "EN(行0)"
    finally:
        raw.stop()


def test_gemma_unreachable_is_a_transient_error():
    translate._FAST = True
    try:
        with pytest.raises(translate.TranslateError) as e:
            translate.translate_ai(cues(1), {"provider": "ollama", "base_url": "http://127.0.0.1:9/v1", "ai_model": "translategemma:4b"})
        assert e.value.transient
    finally:
        translate._FAST = False
