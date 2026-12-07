from anisub import subs

LONG = "今日はとてもいい天気ですね。散歩に行きましょう、そしてアイスクリームを食べましょう。"


def test_split_text_cuts_at_punctuation_and_respects_the_limit():
    parts = subs.split_text(LONG, 28)
    assert parts[0] == "今日はとてもいい天気ですね。" and all(len(p) <= 28 for p in parts) and "".join(parts) == LONG
    assert subs.split_text("あ" * 70, 28) == ["あ" * 28, "あ" * 28, "あ" * 14]
    assert subs.split_text("", 28) == [] and subs.split_text("短い", 28) == ["短い"]


def test_shape_splits_long_cues_in_proportion_and_never_overlaps():
    out = subs.shape([{"start": 0, "end": 10, "ja": LONG, "en": ""}, {"start": 10.1, "end": 10.3, "ja": "うん", "en": ""}])
    assert [c["ja"] for c in out][:2] == ["今日はとてもいい天気ですね。", "散歩に行きましょう、そしてアイスクリームを食べましょう。"]
    assert abs(out[0]["end"] - out[1]["start"]) < 0.05 and out[1]["end"] == 10.0
    assert all(a["end"] <= b["start"] for a, b in zip(out, out[1:]))
    assert out[2]["end"] - out[2]["start"] >= 0.79                      # a tiny cue is kept on screen long enough


def test_shape_does_not_steal_time_from_the_next_cue():
    out = subs.shape([{"start": 0, "end": 0.2, "ja": "え", "en": ""}, {"start": 0.4, "end": 2, "ja": "何", "en": ""}])
    assert out[0]["end"] <= out[1]["start"] and out[1]["start"] == 0.4


def test_shape_halves_a_single_cue_that_stays_too_long_on_screen():
    out = subs.shape([{"start": 0, "end": 12, "ja": "これはひとつのながいぶんしょうです", "en": ""}], max_chars=40, max_len=7)
    assert len(out) == 2 and out[0]["ja"] + out[1]["ja"] == "これはひとつのながいぶんしょうです"


def test_shape_drops_empty_and_backwards_cues():
    assert subs.shape([{"start": 1, "end": 1, "ja": "あ", "en": ""}, {"start": 2, "end": 3, "ja": " ", "en": ""}]) == []


CUES = [{"start": 1.5, "end": 3.25, "ja": "こんにちは", "en": "Hello"}, {"start": 4, "end": 5, "ja": "はい", "en": ""}]


def test_srt_modes_and_roundtrip():
    both = subs.to_srt(CUES, "both")
    assert both.startswith("1\n00:00:01,500 --> 00:00:03,250\nHello\nこんにちは\n")
    assert subs.to_srt(CUES, "both", first="ja").split("\n")[2:4] == ["こんにちは", "Hello"]
    assert subs.to_srt(CUES, "ja").count("-->") == 2
    en = subs.to_srt(CUES, "en")
    assert "Hello" in en and "はい" in en                                 # an untranslated line shows in Japanese
    back = subs.parse_srt(subs.to_srt(CUES, "ja"), "ja")
    assert [(c["start"], c["end"], c["ja"]) for c in back] == [(1.5, 3.25, "こんにちは"), (4.0, 5.0, "はい")]


def test_srt_skips_cues_with_no_text_for_that_mode_and_renumbers():
    c = [{"start": 0, "end": 1, "ja": "", "en": ""}, {"start": 2, "end": 3, "ja": "あ", "en": ""}]
    assert subs.to_srt(c, "ja").startswith("1\n00:00:02,000")


def test_vtt_uses_dots():
    assert "00:00:01.500 --> 00:00:03.250" in subs.to_vtt(CUES, "en") and subs.to_vtt(CUES).startswith("WEBVTT")


def test_ass_has_two_styles_for_both_and_escapes_braces():
    ass = subs.to_ass([{"start": 0, "end": 1, "ja": "あ{b}", "en": "A\nB"}], "both")
    assert "Style: Main" in ass and "Style: Second" in ass
    lines = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    assert len(lines) == 2 and "MainEn,,0,0,0,,A\\NB" in lines[0] and "あ｛b｝" in lines[1] and "0:00:00.00,0:00:01.00" in lines[0]
    assert len([l for l in subs.to_ass(CUES, "en").splitlines() if l.startswith("Dialogue")]) == 2


def test_parse_time():
    assert subs.parse_time("01:02:03,500") == 3723.5 and subs.parse_time("2:03.5") == 123.5


def test_align_puts_each_translated_segment_on_the_cue_it_overlaps_most():
    cues = [{"start": 0, "end": 2, "ja": "a", "en": ""}, {"start": 3, "end": 5, "ja": "b", "en": ""}, {"start": 7, "end": 8, "ja": "c", "en": ""}]
    segs = [{"start": 0.2, "end": 1.8, "text": "One"}, {"start": 3.1, "end": 4, "text": "Two"}, {"start": 4, "end": 5.5, "text": "and more"}, {"start": 6, "end": 6.2, "text": "Hm"}]
    out = subs.align_by_time(cues, segs)
    assert [c["en"] for c in out] == ["One", "Two and more", "Hm"]       # "Hm" fell in a silence: nearest cue by middle point
    assert out[0]["ja"] == "a"


def test_a_split_line_is_cut_where_its_words_really_are():
    c = {"start": 0, "end": 9, "ja": "今日はいい天気ですね。散歩に行きましょう", "en": "",
         "words": [(1, 2, "今日は"), (2, 3, "いい"), (3, 4, "天気です"), (4, 4.5, "ね。"), (6, 7, "散歩に"), (7, 8, "行きましょう")]}
    out = subs.shape([c], max_chars=14)
    assert [(x["ja"], x["start"], x["end"]) for x in out] == [("今日はいい天気ですね。", 1, 4.5), ("散歩に行きましょう", 6, 8)]
    c["words"] = [(1, 2, "ちがう")]                                         # words that do not spell the text: back to dividing by length
    assert subs.shape([c], max_chars=14)[0]["start"] == 0


def test_ass_gives_each_language_a_font_that_has_its_letters_and_has_looks():
    cu = [{"start": 1, "end": 3, "ja": "こんにちは", "en": "Hello"}, {"start": 4, "end": 5, "ja": "なに", "en": ""}]
    a = subs.to_ass(cu, "both", "en")
    assert "Style: MainEn,Arial," in a and "Style: MainJa,Yu Gothic," in a and "Style: SecondJa,Yu Gothic," in a
    assert ",MainEn,,0,0,0,,Hello" in a and ",SecondJa,,0,0," in a and ",MainJa,,0,0,0,,なに" in a        # a Japanese-only line gets the Japanese font
    jp = subs.to_ass(cu, "ja")
    assert ",MainJa,,0,0,0,,こんにちは" in jp and "Hello" not in jp
    assert "&H009C4F1B" in subs.to_ass(cu, "both", style="anime")                       # the blue edge
    assert ",3,4,0,2,60,60,50,1" in subs.to_ass(cu, "both", style="boxed")               # BorderStyle 3 = a box
    assert "Style: MainEn,Meiryo," in subs.to_ass(cu, "both", font="Meiryo")
    assert subs.to_ass(cu, "both", style="nonsense") == subs.to_ass(cu, "both")


def test_one_english_sentence_over_several_lines_is_shared_out_not_left_on_one():
    cues = [{"start": 0, "end": 2, "ja": "a", "en": ""}, {"start": 2, "end": 4, "ja": "b", "en": ""}, {"start": 4, "end": 6, "ja": "c", "en": ""}]
    out = subs.align_by_time(cues, [{"start": 0, "end": 6, "text": "Wait, I was going to say something. But now I forgot it all."}])
    got = [c["en"] for c in out]
    assert all(got) and " ".join(got) == "Wait, I was going to say something. But now I forgot it all."
    assert got[0].startswith("Wait") and got[2].endswith("all.")
    one = subs.align_by_time(cues[:2], [{"start": 0, "end": 4, "text": "Okay."}])
    assert [c["en"] for c in one] == ["Okay.", ""]                       # fewer words than lines: it stays whole, on one


def test_a_segment_that_only_brushes_a_line_does_not_split_into_it():
    cues = [{"start": 0, "end": 3, "ja": "a", "en": ""}, {"start": 3.05, "end": 6, "ja": "b", "en": ""}]
    out = subs.align_by_time(cues, [{"start": 0, "end": 3.1, "text": "Hello there friend"}])
    assert [c["en"] for c in out] == ["Hello there friend", ""]
