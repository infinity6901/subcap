"""The names list ("日本語 = English"), applied three ways: only the entries a request can use go into its prompt; after
the answer, each one that should have been used is checked; and a Japanese name the model left untranslated is swapped
for its English."""
import re

_SPLIT = re.compile(r"\s*[=＝:：]\s*")


def parse(text: str) -> list[tuple[str, str]]:
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = _SPLIT.split(line, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            out.append((parts[0].strip(), parts[1].strip()))
    return out


def relevant(terms: list[tuple[str, str]], text: str) -> list[tuple[str, str]]:
    return [(s, t) for s, t in terms if s in text]


def block(terms: list[tuple[str, str]]) -> str:
    return "\n".join(f"{s} = {t}" for s, t in terms)


def _has(target: str, english: str) -> bool:
    return bool(re.search(r"(?<![A-Za-z])" + re.escape(target) + r"(?![A-Za-z])", english, re.I))


def violations(ja: str, en: str, terms: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Terms present in the Japanese whose English spelling is not in the translation."""
    return [(s, t) for s, t in terms if s in ja and not _has(t, en or "")]


def leak(en: str, terms: list[tuple[str, str]]) -> str:
    """A name the model left in Japanese becomes its English spelling."""
    for s, t in sorted(terms, key=lambda p: -len(p[0])):
        if s in (en or ""):
            en = en.replace(s, t)
    return en
