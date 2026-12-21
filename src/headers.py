"""Running headers and footers of a PDF (lines repeated on many pages), so quotes can leave them out.
Used by the chat answers (rag.py) and the study guide (study.py)."""
import re
from collections import Counter


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _line_key(line: str) -> str:
    """A line with digits ignored, so "Page 3" and "Page 14" are the same running header."""
    return re.sub(r"\d+", "#", _norm(line))


def repeated_lines(page_texts: dict[int, str]) -> set[str]:
    """Lines (see _line_key) that repeat on at least max(3, 30% of) the pages: headers and footers."""
    seen = Counter()
    for text in page_texts.values():
        for k in {_line_key(ln) for ln in text.splitlines() if ln.strip()}:
            seen[k] += 1
    return {k for k, c in seen.items() if c >= max(3, 0.3 * len(page_texts))}


def page_headers(page_texts: dict[int, str], max_words: int = 12) -> set[str]:
    """repeated_lines, plus short lines with a page number that repeat on 3 or more pages.
    A chapter's running header ("12 | Chapter 1. Proximity Service") repeats only within its
    chapter, too few pages to pass the 30% rule, but its changing page number gives it away."""
    seen = Counter()
    for text in page_texts.values():
        for k in {_line_key(ln) for ln in text.splitlines() if ln.strip()}:
            seen[k] += 1
    short = {k for k, c in seen.items() if c >= 3 and "#" in k and len(k.split()) <= max_words}
    return repeated_lines(page_texts) | short


def is_header(text: str, headers: set[str]) -> bool:
    """True when the whole text is one running header or footer line."""
    return _line_key(text) in headers


# A page header glued to the start of a sentence: four or more words in capitals, then a page
# number, then the sentence ("A. FOG: AN EVOLUTIONARY THEORY OF ... 33 The cultural ...").
# Caught even when the header is on too few pages to count as repeated.
_CAPS_HEADER = re.compile(r"^(?:[A-Z0-9][A-Z0-9.:,'&()-]*\s+){4,}\d{1,4}\s+(?=[A-Z][a-z])")


def trim_headers(text: str, repeated: set[str]) -> str:
    """The sentence without running headers at its start (what is left is still word for word)."""
    text = _CAPS_HEADER.sub("", text.strip(), count=1)
    words = text.split()
    cut = True
    while cut and words:
        cut = False
        for n in range(1, min(len(words), 30) + 1):
            if _line_key(" ".join(words[:n])) in repeated:
                words, cut = words[n:], True
                break
    return " ".join(words)
