from anisub import names

CUES = [{"ja": "田中さん、おはよう。"}, {"ja": "田中さんはどこ？"}, {"ja": "ユキちゃん、来て。"}, {"ja": "ユキちゃんだ！"},
        {"ja": "エクスカリバーを抜いた。"}, {"ja": "エクスカリバー！"}, {"ja": "そうだね。"}]


def test_finds_people_and_repeated_katakana_most_frequent_first():
    got = {c["ja"]: c["count"] for c in names.find(CUES)}
    assert got == {"田中": 2, "ユキ": 2, "エクスカリバー": 2}


def test_one_off_words_are_left_out():
    assert names.find([{"ja": "佐藤さん、こんにちは。"}]) == []


def test_suggestions_are_romaji_without_an_ai():
    out = names.suggest(names.find(CUES), {"base_url": "https://x.example/v1", "api_key": ""})
    assert {c["ja"]: c["en"] for c in out}["田中"] == "Tanaka" and {c["ja"]: c["en"] for c in out}["ユキ"] == "Yuki"


def test_the_ai_spelling_wins_when_it_answers(monkeypatch):
    monkeypatch.setattr(names.translate, "_chat", lambda *a, **k: '[{"i": 0, "en": "Excalibur"}]')
    out = names.suggest([{"ja": "エクスカリバー", "count": 2, "example": "x"}], {"base_url": "http://localhost:1/v1", "api_key": ""})
    assert out[0]["en"] == "Excalibur"

