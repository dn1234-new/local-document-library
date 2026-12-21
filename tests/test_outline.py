"""Offline checks for questions about a whole document (src/outline.py). No Ollama needed.

    python tests/test_outline.py
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.documents import Document  # noqa: E402

import chunker  # noqa: E402
import library  # noqa: E402
import loader  # noqa: E402
import outline  # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if not ok and detail else ""))
    failed += not ok


class Ix:
    def __init__(self, chunks):
        self.chunks = chunks


def index_of(path: Path) -> Ix:
    docs, _ = loader.load_file(path)
    for d in docs:
        d.metadata.setdefault("source_file", path.name)
        d.metadata.setdefault("source", str(path))
    return Ix(chunker.chunk_documents(docs))


print("which questions")
for q, want in [("list the contents of the book", "contents"), ("I mean list the table of contents", "contents"),
                ("What chapters does this document have?", "contents"), ("show chapters", "contents"),
                ("what are the system architectures described in this book", "summary"),
                ("What is this book about?", "summary"), ("summarize the document", "summary"),
                ("What is the standard deduction for head of household?", None),
                ("What is a foster child?", None), ("Which states are community property states?", None)]:
    check(f"{q!r} -> {want}", outline.looks_like_overview(q) == want, outline.looks_like_overview(q))
calls = []


def fake_ask(prompt, stage="chat"):
    calls.append(prompt)
    return '{"scope": "specific"}' if "dependents" in prompt else '{"scope": "whole"}'


check("a specific question that mentions the guide is left to the usual search",
      outline.is_overview("What does the guide say about dependents who are students?", fake_ask, library.rag.parse) is None)
check("an overview question is confirmed", outline.is_overview(
    "what are the system architectures described in this book", fake_ask, library.rag.parse) == "summary")
n = len(calls)
check("'table of contents' needs no model call", outline.is_overview("list the table of contents", fake_ask,
                                                                     library.rag.parse) == "contents" and len(calls) == n)

print("outlines")
p501 = ROOT / "tests" / "public" / "p501.pdf"
o = outline.outline(index_of(p501), p501.name)
check("IRS p501: its bookmarks, without the 'Contents' entry", o["how"] == "bookmarks"
      and o["items"][0]["title"] == "What’s New" and o["items"][0]["page"] == 1, o["items"][:2])
shown = outline.render(o)
check("a long outline is shown to the depth that fits", len(shown.splitlines()) <= 40
      and "- Dependents (page 11)" in shown, len(shown.splitlines()))
ix = index_of(p501)
for c in ix.chunks:
    c.metadata["source"] = "/nowhere/p501.pdf"   # no PDF to read bookmarks from: the contents page is used
o = outline.outline(ix, p501.name)
titles = {it["title"]: it.get("page") for it in o["items"]}
check("IRS p501 without bookmarks: contents page found", o["how"] == "contents page" and len(o["items"]) >= 12, o["how"])
check("IRS p501: entries with the pages they start on", titles.get("Dependents") == 11
      and titles.get("Filing Status") == 5 and titles.get("Standard Deduction") == 23, titles)
check("IRS p501: a title wrapped over two lines is joined",
      "Social Security Numbers (SSNs) for Dependents" in titles, list(titles))
bm = ROOT / "tests" / "fixtures" / "study_bookmarked.pdf"
o = outline.outline(index_of(bm), bm.name)
check("bookmarks are used when the PDF has them", o["how"] == "bookmarks"
      and [it["title"] for it in o["items"]][:2] == ["Diodes", "Rectifiers"], o)

# A scanned book as OCR gives it: "Chapter1" glued, a stray "_", printed page numbers 1 lower
# than the PDF's own (a cover page), an entry without a number.
pages = {0: "COVER", 1: "Contents\n\nForeword ii\n\nChapter1 Proximity Service\n\nChapter 2 Nearby Friends 3\n"
                       "Chapter 3 _ Google Maps 4\nChapter4 Message Queue 5\n\nIndex 6",
         2: "Chapter 1\nProximity Service\nA proximity service finds nearby places.",
         3: "Nearby Friends\nThis chapter designs a feature that shows friends nearby.",
         4: "Google Maps\nWe design a simple version of Google Maps.",
         5: "Message Queue\nA distributed message queue decouples producers from consumers.",
         6: "Index\nads 3, 4"}
chunks = [Document(page_content=t, metadata={"source_file": "scan.pdf", "source": "/nowhere/scan.pdf", "page": p})
          for p, t in pages.items()]
o = outline.outline(Ix(chunks), "scan.pdf")
got = [(it["title"], it.get("page")) for it in o["items"]]
check("scanned book: chapter titles cleaned", [t for t, _ in got][:4] ==
      ["Chapter 1 Proximity Service", "Chapter 2 Nearby Friends", "Chapter 3 Google Maps", "Chapter 4 Message Queue"], got)
check("scanned book: printed pages shifted to the PDF's pages", dict(got).get("Chapter 2 Nearby Friends") == 4
      and dict(got).get("Chapter 4 Message Queue") == 6, got)
plain = [Document(page_content="Some notes about tides.\nThey rise and fall.", metadata={"source_file": "n.md", "page": 0})]
check("a document without contents or headings has no outline", outline.outline(Ix(plain), "n.md")["how"] == "none")

print("answers")
with tempfile.TemporaryDirectory() as tmp:
    old, new = Path(tmp) / "old.pdf", Path(tmp) / "book.pdf"
    old.write_text("x")
    new.write_text("x")
    import os
    os.utime(old, (1, 1))
    mine = [Document(page_content=c.page_content, metadata={**c.metadata, "source": str(new), "source_file": "book.pdf"})
            for c in chunks] + [Document(page_content="Old notes", metadata={"source": str(old), "source_file": "old.pdf", "page": 0})]
    lib = library.Library({"irs": index_of(p501), library.PRIVATE: Ix(mine)})
    r = lib.overview("list the table of contents", "contents")
    check("'this book' means the user's newest own document", r["status"] == "answered" and r["collection"] == library.PRIVATE
          and "Contents of book.pdf" in r["answer"] and "Chapter 2 Nearby Friends (page 4)" in r["answer"], r["answer"][:200])
    r = lib.overview("list the contents of p501", "contents")
    check("a document named in the question is used", "Contents of p501.pdf" in r["answer"], r["answer"][:120])
    lib2 = library.Library({"irs": index_of(p501), "other": index_of(bm)})
    r = lib2.overview("list the contents of the book", "contents")
    check("several documents and none named: asks which", r["status"] == "clarify" and "p501.pdf" in r["answer"]
          and "study_bookmarked.pdf" in r["answer"], r["answer"])
    r = lib2.overview("list the contents of the notes", "contents")   # nothing named, still asks
    check("the asking reply never invents a document", r["status"] == "clarify")
    only = library.Library({"irs": index_of(p501)})
    r = only.overview("List the table of contents of ‘system design interview’ book/pdf", "contents")
    check("a named book the asker cannot search: says so, no other book's contents", r["status"] == "unsure"
          and "system design interview" in r["answer"] and "Contents of" not in r["answer"], r["answer"][:150])
    r = only.overview("What architectures does this book describe i.e. the book by Alex Xu", "summary")
    check("an author the document never mentions: says so", r["status"] == "unsure" and "Alex Xu" in r["answer"], r["answer"][:150])
    check("no name given: the only document is used", "Contents of p501.pdf" in
          only.overview("List the table of contents", "contents")["answer"])
    named = library.Library({"irs": index_of(p501), library.PRIVATE: Ix(mine)})
    r = named.overview("List the table of contents of 'Google Maps' book", "contents")
    check("a name found in the user's own book is accepted", "Contents of book.pdf" in r["answer"], r["answer"][:150])
    lib3 = library.Library({"notes": Ix(plain)})
    r = lib3.overview("table of contents", "contents")
    check("no outline: says so instead of guessing", r["status"] == "unsure" and "could not find" in r["answer"])
    check("no outline for a summary question: the usual search runs", lib3.overview("what is this book about", "summary") is None)
    import rag
    saved = rag.write_answer
    rag.write_answer = lambda q, sl, extra="": {"none": False, "kept": [{"text": "It designs four systems.", "cites": [1]}],
                                               "dropped": [], "used": [sl[0]]}
    r = lib.overview("what systems are described in this book", "summary")
    rag.write_answer = saved
    check("summary: checked sentences plus what the book covers", r["status"] == "answered"
          and r["answer"].startswith("It designs four systems.") and "Chapter 3 Google Maps" in r["answer"], r["answer"][:200])

print("\nall passed" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
