"""Offline checks for "how does X work" answers from the matching chapter (src/topic.py) and for
leaving page headers out of the candidate sentences (src/headers.py). No Ollama needed.

    python tests/test_topic.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

import headers  # noqa: E402
import rag  # noqa: E402
import topic  # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if not ok and detail else ""))
    failed += not ok


print("which questions")
for q, want in [("how does a proximity service work?", "proximity service"),
                ("How do the nearby friends work", "nearby friends"),
                ("Explain how Google Maps works", "Google Maps"),
                ("describe the design of a message queue", "message queue"),
                ("how would you design a chat system?", "chat system"),
                ("Tell me about the proximity service in this book", "proximity service"),
                ("What is the standard deduction for head of household?", None),
                ("What is a proximity service?", None), ("Who can claim a dependent?", None)]:
    check(f"{q!r} -> {want}", topic.subject(q) == want, topic.subject(q))
for x, title, want in [("proximity service", "Chapter 1 Proximity Service", True),
                       ("google maps", "Chapter 3 Google Maps", True),
                       ("maps", "Chapter 3 Google Maps", True),
                       ("a chat system", "Chapter 4 Message Queue", False),
                       ("the nearby friends feature", "Chapter 2 Nearby Friends", True),
                       ("service", "Chapter 1 Proximity Service", False)]:
    check(f"{x!r} names {title!r}: {want}", topic._matches(x, title) == want)

# Public questions: how many would take the new path at all (they should be few).
asked = []
for f in sorted((ROOT / "tests" / "public").glob("*_questions.json")):
    for item in json.loads(f.read_text()):
        q = item.get("question") if isinstance(item, dict) else None
        if q:
            asked.append(q)
caught = [q for q in asked if topic.subject(q)]
print(f"  {len(caught)} of {len(asked)} public questions ask how something works: {caught[:6]}")

print("page headers")
words = ["geohash", "quadtrees", "caching", "sharding", "replicas"]
pages = {p: f"{10 + 2 * p} | Chapter 1. Proximity Service\nThis page is about {w} and how it is used."
         for p, w in enumerate(words)}
pages[5] = "Chapter 2 Nearby Friends\nSomething else."
found = headers.page_headers(pages)
check("a chapter's running header with a page number is a header", headers.is_header("16 | Chapter 1. Proximity Service", found))
check("a real sentence is not", not headers.is_header("This page is about caching and how it is used.", found))
check("a short line without a page number on few pages is not", not headers.is_header("Chapter 2 Nearby Friends", found))

print("answers from the chapter")
book = {0: "COVER", 1: "Contents\n\nChapter 1 Proximity Service 1\nChapter 2 Nearby Friends 6\nIndex 8",
        2: "Chapter 1\nProximity Service\nA proximity service finds nearby places such as restaurants, "
           "hotels and shops for a user who shares a location.",
        3: "4 | Chapter 1. Proximity Service\nThe service splits the map into grids with geohash so a search "
           "reads only a few cells near the user.",
        4: "6 | Chapter 1. Proximity Service\nA location service answers searches and a business service "
           "handles writes from business owners.",
        5: "8 | Chapter 1. Proximity Service\nRead replicas of the database take the search load while the "
           "primary takes the writes.",
        6: "10 | Chapter 1. Proximity Service\nReference Material",
        7: "Chapter 2\nNearby Friends\nThis chapter designs a feature that shows friends nearby over websockets "
           "and pushes location updates.",
        8: "Index\nads 3, 4"}


class Ix:
    def __init__(self, chunks):
        self.chunks = chunks
        self.ids = [f"c{i}" for i in range(len(chunks))]
        self.vectors = np.array([[1.0, 0.1 * i] for i in range(len(chunks))], dtype=np.float32)


ix = Ix([Document(page_content=t, metadata={"source_file": "book.pdf", "source": "/nowhere/book.pdf", "page": p})
         for p, t in book.items()])
sec = topic.find_section("proximity service", ix)
check("the matching chapter and where it ends", sec and sec[1]["title"] == "Chapter 1 Proximity Service"
      and sec[1]["page"] == 3 and sec[2] == 7, sec)
saved = rag.embed_query, rag.write_answer
seen = {}
rag.embed_query = lambda text: np.array([1.0, 0.0], dtype=np.float32)


def fake_write(question, shortlist, extra="", max_sentences=None):
    seen["texts"] = [u["text"] for u in shortlist]
    seen["n"] = max_sentences
    return {"none": False, "kept": [{"text": "It splits the map into geohash grids.", "cites": [2]}],
            "dropped": [], "used": [shortlist[1]]}


rag.write_answer = fake_write
try:
    r = topic.answer(ix, "how does a proximity service work?")
    check("answered from the chapter only, in page order", r and r["status"] == "answered"
          and len(seen["texts"]) == 4 and "geohash" in seen["texts"][1]
          and not any("websockets" in t for t in seen["texts"]), seen.get("texts"))
    check("page headers are left out of the passages", not any("| Chapter 1." in t for t in seen["texts"]), seen.get("texts"))
    check("the writer may write a longer answer", seen["n"] == topic.MAX_SENTENCES)
    check("the citation is the cited chapter page", r["evidence"][0]["page"] == 4 and r["evidence"][0]["cited"], r["evidence"])
    check("a question about something no chapter names goes the usual way",
          topic.answer(ix, "how does a payment system work?") is None)
    rag.write_answer = lambda q, sl, extra="", max_sentences=None: {"none": False, "kept": [], "dropped": [{"text": "x"}], "used": []}
    check("no supported sentence: the usual way", topic.answer(ix, "how does a proximity service work?") is None)
finally:
    rag.embed_query, rag.write_answer = saved

print("\nall passed" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
