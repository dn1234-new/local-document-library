"""Questions about a whole document: its contents, chapters, or what it covers.

The normal answer path finds a few sentences that share words with the question. That fails for
"list the table of contents" or "what does this book cover": no single sentence answers them, and
word matches mislead ("contents of the book" matched "order book"). So these questions are spotted
first and answered from the document's outline instead:

  1. The outline of each document, built when first needed and kept per file version:
     the PDF's own bookmarks; else its contents page (a page among the first ones headed
     "Contents", or full of "title .... 12" lines); else its chapter headings ("Chapter 3 ...").
     Each entry gets the page where its title appears in the document, when it can be found.
  2. is_overview(question): "contents" (list the outline) or "summary" (what the document covers,
     answered by the writer from the outline entries, each sentence checked like any answer), or None.
     A cheap word test comes first; unless the question is short or says "table of contents",
     one model call confirms it, because
     "what does the guide say about dependents" is a specific question, not an overview.
  3. Which document: one named in the question; else the user's newest own document; else the only
     document; else the reply asks which one and lists them.

Works for any document type the loader reads (PDF text or OCR, Word, text, Markdown); generic,
no document-specific rules.
"""
import re
from pathlib import Path

DOC_REF = re.compile(r"\b(this|the|that|your|my|attached|uploaded|whole|entire)\s+(book|document|doc|pdf|file|guide|"
                     r"publication|paper|manual|report|text|ebook|e-book)s?\b", re.I)
TOC_WORDS = re.compile(r"\btable\s+of\s+contents?\b|\btoc\b", re.I)
PART_WORDS = re.compile(r"\b(contents|chapters|outline|sections|chapter\s+(list|titles|names))\b", re.I)
SUMMARY_WORDS = re.compile(r"\b(summar\w*|overview|about|cover\w*|describ\w*|discuss\w*|explain\w*|topics|subjects|"
                           r"main\s+(ideas|points|themes)|architectures|designs|systems|case\s+studies)\b", re.I)

SCOPE_PROMPT = """Question: {question}

Is this question about the document as a whole (what it covers, its main topics, chapters or
structure), or about one specific fact, rule or topic inside it?
Reply with JSON only: {{"scope": "whole"}} or {{"scope": "specific"}}"""

TOC_HEAD = re.compile(r"^\s*(table\s+of\s+)?contents?\s*$", re.I)
TOC_LINE = re.compile(r"^\s*(?P<title>\S.{1,118}?)[\s.·•…_\-]{1,}(?P<page>\d{1,4})\s*$")
HEADING = re.compile(r"^\s*((chapter|part)\s*(\d{1,3}|\s[ivxlc]{1,6})\b[\s:.\-–—]*.{0,90})$", re.I)
FIRST_PAGES = 30
MAX_ITEMS = 80

_cache: dict[tuple, dict] = {}


# ---------- which questions ----------

def looks_like_overview(question: str) -> str | None:
    """'contents', 'summary' (still to be confirmed by is_overview) or None, from words alone."""
    q = " ".join(question.split())
    if len(q.split()) > 25:
        return None
    if TOC_WORDS.search(q) or (PART_WORDS.search(q) and (DOC_REF.search(q) or len(q.split()) <= 6)):
        return "contents"
    if SUMMARY_WORDS.search(q) and DOC_REF.search(q):
        return "summary"
    return None


def is_overview(question: str, ask=None, parse=None) -> str | None:
    kind = looks_like_overview(question)
    q = " ".join(question.split())
    if kind is None or ask is None or TOC_WORDS.search(q) or len(q.split()) <= 6:
        return kind
    got = parse(ask(SCOPE_PROMPT.format(question=question), stage="condense"))
    return kind if isinstance(got, dict) and str(got.get("scope", "")).lower() == "whole" else None


# ---------- the outline of one document ----------

def _page_texts(index, file: str) -> dict[int, str]:
    """{0-based page: text} of one file, joined from its chunks (overlaps removed)."""
    pages: dict[int, str] = {}
    for c in index.chunks:
        m = c.metadata
        if m.get("source_file") != file:
            continue
        p = int(m["page"]) if str(m.get("page", "")).isdigit() else 0
        a, b = pages.get(p, ""), c.page_content
        k = next((k for k in range(min(len(a), len(b), 300), 10, -1) if a.endswith(b[:k])), 0)
        pages[p] = (a + ("\n" if a and not k else "") + b[k:]) if a else b
    return pages


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _locate(items: list[dict], pages: dict[int, str], after: int = -1) -> None:
    """Turn printed page numbers into the document's own pages. Printed numbers often differ from
    the PDF's by a fixed amount (cover and front pages): the offset that puts the most titles at the
    start of a line on their page is taken, when at least two (or the only one) agree."""
    starts = {p: [_norm(x) for x in t.splitlines() if x.strip()] for p, t in pages.items() if p > after}   # not the contents page itself

    def on(title: str, p: int) -> bool:   # the title, or the title without its "Chapter 3", opens a line
        wants = {_norm(title), _norm(re.sub(r"(?i)^\s*(chapter|part)\s*\w{1,6}\b[\s:.\-–—]*", "", title))}
        return any(len(w) >= 4 and x.startswith(w) for w in wants for x in starts.get(p, []))
    numbered = [it for it in items if it.get("printed_page")]
    if not numbered:
        return
    best, hits = None, 0
    for off in range(-5, 60):
        n = sum(1 for it in numbered if on(it["title"], it["printed_page"] - 1 + off))
        if n > hits:
            best, hits = off, n
    if best is not None and (hits >= 2 or len(numbered) == 1):
        for it in numbered:
            p = it["printed_page"] + best
            if 1 <= p <= max(pages) + 1:
                it["page"] = p


def _bookmarks(path: Path) -> list[dict]:
    """The document's own contents: PDF bookmarks, or an EPUB's (or converted Kindle book's) table of contents."""
    import formats
    if path.suffix.lower() in formats.EPUB | formats.KINDLE and path.exists():
        try:
            book = path if path.suffix.lower() in formats.EPUB else formats.kindle_as_epub(path)
            return formats.epub_toc(book)[:MAX_ITEMS]
        except ValueError:
            return []
    if path.suffix.lower() != ".pdf" or not path.exists():
        return []
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(path))
        try:
            out = []
            for b in doc.get_toc():   # pypdfium2 PdfBookmark: level counts from 0
                dest = b.get_dest()
                page = dest.get_index() if dest is not None else None
                if b.get_title().strip() and not TOC_HEAD.match(b.get_title()):
                    out.append({"title": _clean(b.get_title()), "level": b.level + 1,
                                "page": page + 1 if page is not None else None})
            return out[:MAX_ITEMS]
        finally:
            doc.close()
    except Exception:
        return []


def _toc_like(text: str) -> bool:
    lines = [x for x in text.splitlines() if x.strip()]
    hits = sum(1 for x in lines if TOC_LINE.match(x))
    return hits >= 5 and hits >= 0.4 * len(lines)


def _clean(title: str) -> str:
    """OCR noise out of a title: "Chapter1" -> "Chapter 1", lone "_" or "|" marks, extra spaces."""
    title = re.sub(r"(?i)\b(chapter|part)(\d)", r"\1 \2", title)
    title = re.sub(r"(?<!\S)[_|~«»•·]+(?!\S)", " ", title)
    return " ".join(title.split()).strip(" .-_")


def _toc_entries(lines: list[str]) -> tuple[list[dict], bool]:
    """Contents entries from lines that follow a contents heading; True when the list ran to the end
    (it may continue on the next page). A title wrapped over two lines is joined."""
    items, pending, misses = [], "", 0
    for x in lines:
        x = x.strip()
        if not x:
            continue
        m = TOC_LINE.match(x)
        if m:
            title = re.sub(r"[\s.·•…_\-]+$", "", f"{pending} {m.group('title')}".strip())
            pending, misses = "", 0
            if len(title) >= 3 and not TOC_HEAD.match(title) and not title.isdigit():
                items.append({"title": _clean(title), "level": 2 if re.match(r"^\d+\.\d+", title) else 1,
                              "printed_page": int(m.group("page"))})
        elif HEADING.match(x):
            items.append({"title": _clean(x), "level": 1, "printed_page": None})
            pending, misses = "", 0
        elif len(x) <= 60 and not pending:
            pending = x
        else:
            pending, misses = "", misses + 1
            if misses >= 2 and len(items) >= 3:
                return items, False
    return items, True


def _contents_page(pages: dict[int, str]) -> tuple[list[dict], int]:
    """Entries of the contents page(s) near the start, and the last contents page (or -1)."""
    near = sorted(p for p in pages if p < max(12, min(FIRST_PAGES, len(pages) // 10)))
    items, last = [], -1
    for p in near:
        lines = pages[p].splitlines()
        at = next((i for i, x in enumerate(lines) if TOC_HEAD.match(x)), None)
        if at is None and not _toc_like(pages[p]):
            continue
        items, more = _toc_entries(lines[at + 1:] if at is not None else lines)
        last = p
        while more and last + 1 in pages and _toc_like(pages[last + 1]):
            extra, more = _toc_entries(pages[last + 1].splitlines())
            items += extra
            last += 1
        if len(items) >= 3:
            return items[:MAX_ITEMS], last
        items, last = [], -1
    return [], -1


def _headings(pages: dict[int, str]) -> list[dict]:
    items, seen = [], set()
    for p in sorted(pages):
        for x in pages[p].splitlines()[:6]:   # chapter titles open a page
            m = HEADING.match(x)
            if m and _norm(m.group(1)) not in seen:
                seen.add(_norm(m.group(1)))
                items.append({"title": _clean(m.group(1)), "level": 1, "page": p + 1})
    return items[:MAX_ITEMS]


def outline(index, file: str) -> dict:
    """{"file", "how": "bookmarks" | "contents page" | "headings" | "none", "items": [{title, level, page}]}."""
    src = next((c.metadata.get("source") for c in index.chunks if c.metadata.get("source_file") == file), None)
    path = Path(src) if src else Path(file)
    stamp = path.stat().st_mtime if path.exists() else 0
    key = (str(path), file, stamp, sum(1 for c in index.chunks if c.metadata.get("source_file") == file))
    if key in _cache:
        return _cache[key]
    items, how = _bookmarks(path), "bookmarks"
    if not items:
        pages = _page_texts(index, file)
        items, last = _contents_page(pages)
        how = "contents page"
        if items:
            _locate(items, pages, last)
            for it in items:   # an entry printed without a page number: the first page that opens with it
                if not it.get("page"):
                    want = _norm(it["title"])
                    it["page"] = next((p + 1 for p in sorted(pages) if p > last and any(
                        _norm(x) == want for x in pages[p].splitlines()[:8])), None)
        else:
            items, how = _headings(pages), "headings"
    out = {"file": file, "how": how if items else "none", "items": items}
    _cache[key] = out
    return out


# ---------- which document ----------

def files_in(indexes: dict) -> list[tuple[str, str]]:
    """[(collection, file)] of every document, in collection order."""
    out = []
    for name, ix in indexes.items():
        for f in dict.fromkeys(c.metadata.get("source_file") for c in ix.chunks):
            if f:
                out.append((name, f))
    return out


def pick_document(question: str, indexes: dict, private: str | None = None) -> tuple[str, str] | list:
    """(collection, file) the question is about, or the list of candidates when it is unclear."""
    files = files_in(indexes)
    words = set(_norm(question).split()) - {"the", "a", "of", "this", "book", "document", "pdf", "file", "list",
                                           "contents", "table", "what", "is", "in", "about", "chapters"}
    named = [(n, f) for n, f in files if words & set(w for w in _norm(Path(f).stem).split() if len(w) > 2)]
    if len(named) == 1:
        return named[0]
    if private and private in indexes:
        own = [(n, f) for n, f in files if n == private]
        if own:
            ix = indexes[private]

            def mtime(f):
                src = next((c.metadata.get("source") for c in ix.chunks if c.metadata.get("source_file") == f), "")
                return Path(src).stat().st_mtime if src and Path(src).exists() else 0
            return max(own, key=lambda nf: mtime(nf[1]))
    if len(files) == 1:
        return files[0]
    return files


QUOTED = re.compile(r"[‘'\"“]([^’'\"”]{3,80})[’'\"”]")
PROPER = re.compile(r"(?<![.?!]\s)(?<!^)\b([A-Z][\w’'-]+(?:\s+(?:of|the|and|for|in|to|[A-Z][\w’'-]+))*\s+[A-Z][\w’'-]+)")


def missing_name(question: str, index, file: str) -> str | None:
    """A title or name the question gives ("the 'System Design Interview' book", "by Alex Xu") that
    appears neither in this document's file name nor in its text, or None. Then the question is about
    a document the asker cannot search, and the outline of this one would be the wrong answer."""
    text = _norm(Path(file).stem + " " + " ".join(c.page_content for c in index.chunks
                                                   if c.metadata.get("source_file") == file))
    for name in QUOTED.findall(question) + PROPER.findall(question):
        words = [w for w in _norm(name).split() if w not in {"the", "of", "and", "for", "in", "to", "a"}]
        if words and not all(re.search(rf"\b{re.escape(w)}\b", text) for w in words):
            return name.strip()
    return None


def render(o: dict, limit: int = 40) -> str:
    """The outline as a Markdown list: the deepest levels that fit in `limit` lines."""
    depth = max([it.get("level") or 1 for it in o["items"]] or [1])
    while depth > 1 and sum(1 for it in o["items"] if (it.get("level") or 1) <= depth) > limit:
        depth -= 1
    lines = []
    for it in [it for it in o["items"] if (it.get("level") or 1) <= depth][:limit]:
        where = f" ({it['where']})" if it.get("where") else f" (page {it['page']})" if it.get("page") else (
            f" (printed page {it['printed_page']})" if it.get("printed_page") else "")
        lines.append(("  " * (max(1, it.get("level") or 1) - 1)) + f"- {it['title']}{where}")
    return "\n".join(lines)


def summarize(question: str, index, file: str, o: dict) -> str | None:
    """A short answer to a "what does it cover" question, written from the outline and the opening
    lines of each chapter; each sentence kept only if those passages state it (rag.write_answer)."""
    import rag
    pages = _page_texts(index, file)
    titles = [it["title"] for it in o["items"] if (it.get("level") or 1) == 1] or [it["title"] for it in o["items"]]
    passages = [{"text": f"The contents of {file} list: " + "; ".join(titles[:60]) + "."}]
    for it in [it for it in o["items"] if (it.get("level") or 1) == 1 and it.get("page")][:8]:
        opening = " ".join(pages.get(it["page"] - 1, "").split())[:400]
        if opening:
            passages.append({"text": f"{it['title']} (page {it['page']}): {opening}"})
    written = rag.write_answer(question, passages)
    if written["none"] or not written["kept"]:
        return None
    return " ".join(k["text"] for k in written["kept"])
