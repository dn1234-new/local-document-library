"""Questions about how something a chapter covers works: "how does a proximity service work?",
"explain consistent hashing", "describe the design of a chat system".

The normal answer path gives the writer six short sentences. That is right for a fact, but no six
sentences explain a whole design, and for a broad question the best-matching lines are often
titles and page headers. So when the question asks how something works (or to explain or describe
it) and that thing names a chapter or section in a document's outline (src/outline.py), the writer
gets the passages of that chapter that are closest to the question, up to about PASSAGE_WORDS words,
in page order, and may write a longer answer. Every sentence is still checked against the passages
it cites (rag.write_answer). When nothing matches, or no sentence is supported, the question goes
the usual way.

Generic: no document-specific rules; works for any document with bookmarks, a contents page or
chapter headings. Off with RAG_OVERVIEW=0, like the outline answers.
"""
import re

import numpy as np

import outline

PASSAGE_WORDS = 3000   # how much of the chapter the writer reads
MAX_PASSAGES = 16
MAX_SENTENCES = 12     # an explanation, not a summary of the whole chapter (that is src/summary.py)
EXPLAIN_NOTE = ("\nThis question asks how something works. Explain it so someone new to the topic can follow: "
                "what it is, its main parts, and how they work together, step by step, in up to {n} sentences.")

_LEAD = r"(?:a|an|the|our|your|this|that)\s+"
PATTERNS = [
    re.compile(rf"^how\s+(?:does|do|did|is|are|would|will|can|could)\s+(?:{_LEAD})?(?P<x>.+?)\s+"
               r"(?:work|works|function|operate|get\s+(?:designed|built))\b", re.I),
    re.compile(rf"^(?:how\s+(?:do|does|would|should|can|could)\s+(?:you|we|i|one)\s+|how\s+to\s+)"
               rf"(?:design|build|implement|architect|scale)\s+(?:{_LEAD})?(?P<x>.+?)$", re.I),
    re.compile(rf"^(?:please\s+)?(?:explain|describe|walk\s+me\s+through|tell\s+me\s+about)\s+"
               rf"(?:how\s+)?(?:the\s+design\s+of\s+|the\s+architecture\s+of\s+)?(?:{_LEAD})?(?P<x>.+?)"
               r"(?:\s+(?:works?|is\s+designed|is\s+built))?$", re.I),
    re.compile(rf"^what\s+is\s+the\s+(?:design|architecture)\s+of\s+(?:{_LEAD})?(?P<x>.+?)$", re.I),
]
SUMMARY = re.compile(
    rf"^(?:please\s+|can\s+you\s+|could\s+you\s+)?(?:summari[sz]e|sum\s+up|give\s+(?:me\s+)?(?:a\s+)?(?:summary|overview)\s+of|"
    rf"(?:a\s+)?(?:summary|overview)\s+of)\s+(?:{_LEAD})?(?:(?:chapter|section|part)\s+(?:on|about|called|titled|named)\s+|"
    rf"(?:chapter|section|part)\s+(?=\d)|(?:chapter|section)\s*[:\-]\s*)?(?P<x>.+?)(?:\s+(?:chapter|section))?$", re.I)
TRAILING = re.compile(r"\s*(?:,|;|\bsuch\s+that\b|\bso\s+that\b|\bin\s+(?:simple|plain|easy|detail)\b|\band\s+use\b|"
                      r"\busing\b|\buse\b|\bwith\s+(?:a\s+)?(?:diagram|chart|picture)|\bfor\s+me\b|\bin\s+(?:this|the|my)\s+"
                      r"(?:book|document|pdf|file)\b|\bso\s+i\b|\bthat\s+i\b).*$", re.I)
DIAGRAM_WORDS = re.compile(r"\b(diagrams?|draw|drawing|flow\s*chart|chart|visual\w*|picture|sketch)\b", re.I)
STOP = {"a", "an", "the", "of", "and", "or", "for", "to", "in", "on", "with", "system", "systems", "service",
        "services", "design", "designing", "chapter", "part", "how", "does", "work", "like", "s"}


def wants_summary(question: str) -> str | None:
    """What a "summarize the chapter on X" question names (X, or "2" for "chapter 2"), else None."""
    q = " ".join(question.split()).strip(" ?.!")
    m = SUMMARY.match(q)
    if not m:
        return None
    x = TRAILING.sub("", m.group("x")).strip(" ,.")
    if outline.DOC_REF.search(x) or re.fullmatch(r"(?:the\s+)?(?:whole|entire)\b.*", x, re.I):
        return None   # the whole document: an outline answer (src/outline.py)
    return None if not x or x.lower() in ("book", "document", "doc", "pdf", "file", "guide", "text", "paper", "report",
                                          "the chapter", "chapter", "this", "it", "the book", "this book",
                                          "the document", "this document") else x


def wants_diagram(question: str) -> bool:
    return bool(DIAGRAM_WORDS.search(question))


def subject(question: str) -> str | None:
    """What the question asks to have explained, or None for any other kind of question."""
    q = " ".join(question.split()).strip(" ?.!")
    for p in PATTERNS:
        m = p.match(q)
        if m:
            x = TRAILING.sub("", m.group("x"))
            x = re.sub(r"\s+(?:in|from)\s+(?:this|the|my)\s+(?:book|document|pdf|file|chapter)$", "", x, flags=re.I)
            return x.strip(" ,") or None
    return None


def _words(text: str) -> list[str]:
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in outline._norm(text).split()]


def _matches(x: str, title: str) -> bool:
    """The subject names this outline entry: every word of the subject is in the title, or the
    title's own words (besides "chapter 3", "system", "design") are all in the subject.
    "2" or "chapter 2" names the entry titled "Chapter 2 ..."."""
    num = re.fullmatch(r"(?:(?:chapter|part|section)\s*)?(\d{1,3})", x.strip(), re.I)
    if num:
        return bool(re.match(rf"\s*(?:chapter|part|section)?\s*{num.group(1)}\b", title, re.I))
    title = re.sub(r"(?i)^\s*(chapter|part)\s*\w{1,6}\b[\s:.\-–—]*", "", title)
    xs, ts = _words(x), _words(title)
    xk, tk = [w for w in xs if w not in STOP], [w for w in ts if w not in STOP and not w.isdigit()]
    if not xk or not tk:
        return xs == ts and bool(xs)
    return set(xk) <= set(ts) or set(tk) <= set(xs)


def find_section(x: str, index) -> tuple[str, dict, int | None] | None:
    """(file, outline entry, last page or None) of the first entry whose title the subject names."""
    for _, file in outline.files_in({"": index}):
        items = [it for it in outline.outline(index, file)["items"] if it.get("page")]
        for n, it in enumerate(items):
            if _matches(x, it["title"]):
                level = it.get("level") or 1
                end = next((later["page"] - 1 for later in items[n + 1:]
                            if (later.get("level") or 1) <= level and later["page"] > it["page"]), None)
                return file, it, end
    return None


def _vectors(index, ids: list[int]) -> np.ndarray:
    v = getattr(index, "vectors", None)
    if isinstance(v, np.ndarray) and len(v) == len(index.chunks):
        rows = v[ids].astype(np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return index.unit_vectors([index.chunks[i].page_content for i in ids])


def passages(index, question: str, file: str, first: int, last: int | None) -> list[dict]:
    """The chapter's chunks closest to the question, about PASSAGE_WORDS words, in page order.
    first and last are 1-based pages, as in the outline; chunk pages are 0-based."""
    import rag
    ids = [i for i, c in enumerate(index.chunks) if c.metadata.get("source_file") == file
           and str(c.metadata.get("page", "")).isdigit()
           and first - 1 <= int(c.metadata["page"]) <= (last - 1 if last else 10 ** 9)]
    if not ids:
        return []
    q = rag.embed_query(question)
    q = q / np.linalg.norm(q)
    order = np.argsort(-(_vectors(index, ids) @ q))
    headers = rag._page_headers(index, file)
    chosen, words, seen = [], 0, set()
    for r in order:
        i = ids[int(r)]
        lines = [ln for ln in index.chunks[i].page_content.splitlines() if ln.strip() and ln.strip() not in seen]
        text = " ".join(ln.strip() for ln in lines if not rag.is_header(ln, headers))
        if len(text.split()) < 8:   # a title or a stray line
            continue
        seen.update(ln.strip() for ln in lines)   # neighbouring chunks overlap
        chosen.append((i, text))
        words += len(text.split())
        if words >= PASSAGE_WORDS or len(chosen) >= MAX_PASSAGES:
            break
    chosen.sort(key=lambda t: (int(index.chunks[t[0]].metadata["page"]), t[0]))
    return [{"text": text, "chunk": i, "score": 0.0, "negated": False, "verified": True, "pair": False}
            for i, text in chosen]


def answer(index, question: str) -> dict | None:
    """A checked answer from the matching chapter, or None to search as usual.
    "Summarize the chapter on X": the chapter's summary (src/summary.py), answer_mode "summary".
    "How does X work": an explanation from the chapter's closest passages, answer_mode "write"."""
    import tracer
    x = wants_summary(question)
    if x:
        with tracer.span("topic", kind="summary", subject=x) as sp:
            found = find_section(x, index)
            sp["section"] = found and {"file": found[0], "title": found[1]["title"], "pages": [found[1]["page"], found[2]]}
            if found:
                return _summary_answer(index, question, *found)
        return None
    x = subject(question)
    if not x:
        return None
    with tracer.span("topic", kind="explain", subject=x) as sp:
        found = find_section(x, index)
        sp["section"] = found and {"file": found[0], "title": found[1]["title"], "pages": [found[1]["page"], found[2]]}
        if not found:
            return None
        return _explain(index, question, *found, sp)


def _summary_answer(index, question: str, file: str, item: dict, last: int | None) -> dict | None:
    import summary
    record = summary.write_summary(index, file, item, last)
    if not record:
        return None
    code = summary.with_diagram(index, file, item, last, record) if wants_diagram(question) else None
    a, b = record["pages"]
    return {"status": "answered", "answer_mode": "summary", "answer": summary.render(record, code, wants_diagram(question)),
            "sources": f"{file}, pages {a}-{b}", "evidence_text": summary.evidence_text(record), "evidence": [],
            "topic": {"file": file, "section": item["title"], "pages": [a, b]}, "rewrites": 0, "trace": [],
            "flagged": [], "cited_invalid": [], "cited_valid": []}


def _explain(index, question: str, file: str, item: dict, last: int | None, sp: dict) -> dict | None:
    import rag
    import summary
    shortlist = passages(index, question, file, item["page"], last)
    sp["passages"] = len(shortlist)
    if not shortlist:
        return None
    written = rag.write_answer(question, shortlist, extra=EXPLAIN_NOTE.format(n=MAX_SENTENCES), max_sentences=MAX_SENTENCES)
    sp["kept"], sp["dropped"] = len(written["kept"]), len(written["dropped"])
    if written["none"] or not written["kept"]:
        return None
    used = written["used"]
    evidence = []
    for u in used:
        e = rag._evidence(index, u)
        q = e["quote"]
        evidence.append({**e, "quote": q if len(q) <= 300 else q[:300].rsplit(" ", 1)[0] + " ...", "cited": True})
    result = {"status": "answered", "answer_mode": "write", "answer": " ".join(k["text"] for k in written["kept"]),
              "evidence": evidence, "written": {"kept": written["kept"], "dropped": written["dropped"]},
              "topic": {"file": file, "section": item["title"], "pages": [item["page"], last]},
              "polarity_differs": False, "partial": False, "rewrites": 0, "trace": [], "flagged": [],
              "context_ids": [index.ids[u["chunk"]] for u in shortlist], "cited_invalid": [],
              "cited_valid": [f"E{i + 1}" for i in range(len(used))]}
    if wants_diagram(question):
        result["diagram"] = summary.diagram(item["title"], [k["text"] for k in written["kept"]] +
                                            [u["text"][:300] for u in used]) or ""
    return result
