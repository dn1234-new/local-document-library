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

print("chapter summaries")
for q, want in [("summarise the chapter on Nearby Friends such that i can understand easily, use diagrams", "Nearby Friends"),
                ("Summarize chapter 2", "2"), ("give me a summary of the proximity service chapter", "proximity service"),
                ("summarize the chapter", None), ("summarize this book", None), ("Summarize the whole document", None),
                ("What is the standard deduction?", None)]:
    check(f"summary of {q!r} -> {want}", topic.wants_summary(q) == want, topic.wants_summary(q))
check("asks for a diagram", topic.wants_diagram("summarise the chapter, use diagrams") and not topic.wants_diagram("summarize it"))
check("'chapter 2' names Chapter 2 only", topic._matches("2", "Chapter 2 Nearby Friends")
      and not topic._matches("2", "Chapter 12 Payment System"))
caught = [q for q in asked if topic.wants_summary(q)]
check(f"no public test question asks for a chapter summary ({len(caught)})", not caught, caught[:5])

import tempfile  # noqa: E402
import summary  # noqa: E402
tmp = Path(tempfile.mkdtemp())
summary.STORE_DIR = tmp
summary.PART_WORDS = 20
parts = summary.chapter_parts(ix, "book.pdf", 3, 7)
check("the chapter is cut into parts in page order, headers left out", len(parts) >= 2 and parts[0]["pages"][0] == 3
      and not any("| Chapter 1." in p["text"] for p in parts) and not any("websockets" in p["text"] for p in parts),
      [(p["pages"], p["text"][:40]) for p in parts])
calls = {"notes": 0, "summary": 0, "diagram": 0}


def fake_ask(prompt, stage="chat"):
    if prompt.startswith("Part "):
        calls["notes"] += 1
        return '{"notes": ["The service uses geohash grids.", "Read replicas take the search load."]}'
    if prompt.startswith("Notes on the chapter"):
        calls["summary"] += 1
        return ('{"sections": [{"heading": "How search works", "sentences": [{"text": "It splits the map into geohash grids.", "notes": [1]},'
                ' {"text": "It is built on the moon.", "notes": [2]}]}, {"heading": "Scaling", "sentences": '
                '[{"text": "Read replicas take the search load.", "notes": [2]}]}]}')
    calls["diagram"] += 1
    return '```mermaid\nflowchart TD\n  A["User"] --> B["Location service"]\n  B --> C["Geohash index"]\n```'


saved_ask, saved_check = rag.ask, rag.check_support
rag.ask = fake_ask
rag.check_support = lambda claim, cited: "moon" not in claim
try:
    item = {"title": "Chapter 1 Proximity Service", "page": 3}
    rec = summary.write_summary(ix, "book.pdf", item, 7)
    check("summary: notes per part, then checked sentences under headings", rec and calls["notes"] == len(parts)
          and [s["heading"] for s in rec["sections"]] == ["How search works", "Scaling"] and rec["dropped"] == 1, rec)
    n = dict(calls)
    again = summary.write_summary(ix, "book.pdf", item, 7)
    check("a summary is written once and kept", again["sections"] == rec["sections"] and calls == n)
    code = summary.with_diagram(ix, "book.pdf", item, 7, rec)
    shown = summary.render(rec, code, True)
    check("diagram: Mermaid code, marked as not checked", code.startswith("flowchart TD") and "```mermaid" in shown
          and "not checked" in shown and "moon" not in shown, shown)
    check("the diagram is kept with the summary", summary.load(summary._store_path(
        ix, "book.pdf", summary._key("book.pdf", item["title"], summary.chapter_parts(ix, "book.pdf", 3, 7))))["diagram"] == code)
    check("Mermaid code inside a chatty reply is found", summary.clean_diagram(
        'Here it is:\n\nflowchart TD\n  A["User"] --> B["Server"]\n\nThis shows the flow.') == 'flowchart TD\n  A["User"] --> B["Server"]')
    check("back matter is not summarized ahead", summary.SKIP_TITLES.match("Index") and summary.SKIP_TITLES.match("Chapter 14 Glossary")
          and not summary.SKIP_TITLES.match("Chapter 2 Nearby Friends"))
    check("a reply that is not a diagram is refused", summary.clean_diagram("Sure! Here is a diagram") is None
          and summary.clean_diagram('flowchart TD\n A --> B\n click A "http://x"') is None)
    r = topic.answer(ix, "summarize the chapter on proximity service, use diagrams")
    check("a summary question gets the chapter summary", r and r["answer_mode"] == "summary"
          and "Summary of Chapter 1 Proximity Service" in r["answer"] and "pages 3-7" in r["sources"], r and r["answer"][:200])
    check("what each sentence was checked against", "pages 3-" in r["evidence_text"])
    check("summary folder is per document folder", summary.folder_dir("/a/b") != summary.folder_dir("/a/c"))
finally:
    rag.ask, rag.check_support = saved_ask, saved_check

print("made ahead of time")
summary.STORE_DIR = Path(tempfile.mkdtemp())
written = []
saved_write = summary.write_summary
summary.write_summary = lambda index, file, item, last, style="": written.append(item["title"])


class Lib:
    indexes = {"mine": ix}


busy = [True]
summary.set_busy_check(lambda: busy.pop() if busy else False)
summary.PRESUMMARIZE = True
lib = Lib()
check("a library is queued once", summary.schedule(lib) and not summary.schedule(lib))
summary._worker.join(timeout=20)
check("every chapter is summarized in the background, after the busy check", written[:2] ==
      ["Chapter 1 Proximity Service", "Chapter 2 Nearby Friends"] and not busy, written)
summary.write_summary = saved_write

print("chat replies")
import cache  # noqa: E402
import server  # noqa: E402
check("same question: case, punctuation, -ise and politeness ignored",
      cache.same_question("Summarise the chapter on Nearby Friends!") == cache.same_question("summarize the chapter on nearby friends")
      and cache.same_question("Can you please tell me the standard deduction for 2025?") == "the standard deduction for 2025")
check("numbers still count", cache.same_question("deduction for 2024") != cache.same_question("deduction for 2025"))
ev = [{"file": "book.pdf", "page": 44, "quote": "Nearby friends are within 5 miles.", "cited": True, "score": 0.8, "negated": False},
      {"file": "book.pdf", "page": 45, "quote": "The app shows 20 friends per page.", "cited": True, "score": 0.7, "negated": False},
      {"file": "book.pdf", "page": 50, "quote": "Other text.", "score": 0.5, "negated": False}]
res = {"status": "answered", "answer_mode": "write", "answer": "Friends within 5 miles are shown, 20 per page.",
       "evidence": ev, "written": {"kept": [], "dropped": []}}
text = server.format_result(res)
check("the answer shows its pages, not the quotes", "Sources: book.pdf, pages 44, 45" in text
      and "within 5 miles are shown" in text and "Nearby friends are within" not in text, text)
full = server.evidence_reply(res)
check("the quotes are kept for 'evidence'", "Nearby friends are within 5 miles." in full and "Other text." in full)
server.remember_evidence(text, full)
reply = "_Searching for: x_\n\n" + server.rag.inert_markdown(text) + "\n\n" + server.time_line(12.4, 0)
got = server.recall_evidence([{"role": "user", "content": "q"}, {"role": "assistant", "content": reply},
                              {"role": "user", "content": "evidence"}])
check("'evidence' after an answer shows its quotes", got == full, got[:120])
got = server.recall_evidence([{"role": "assistant", "content": "I could not find an answer."}, {"role": "user", "content": "evidence"}])
check("'evidence' after a reply without hidden quotes says so", "no quotes left out" in got, got)
check("'evidence' words", all(server.EVIDENCE_WORDS.match(w) for w in ["evidence", "show evidence", "show me the quotes", "sources"])
      and not server.EVIDENCE_WORDS.match("what evidence do I need for a dependent"))
res["diagram"] = "flowchart TD\n A --> B"
check("a diagram is shown, marked as not checked", "```mermaid" in server.format_result(res) and "not checked" in server.format_result(res))
check("time line", server.time_line(12.43, 3.1) == "_Answered in 12.4 s (3.1 s waiting for a turn)_"
      and server.time_line(0.01, 0, True) == "_From saved answers in 0.01 s_" and "2 min 5 s" in server.time_line(125, 0))
docs = Path(tempfile.mkdtemp())
(docs / "a.md").write_text("Refunds are paid within five days.")
server.DATA_DIR, server.AUTO_RELOAD = docs, True
server._library_key = server.documents_key(str(docs))
key = server._answer_key("q", None)
check("single-user mode: saved answers are read first", key is not None)
(docs / "a.md").write_text("Refunds are paid within ten days, starting next year.")
check("a document changed and not indexed yet: no saved answer is used", server._answer_key("q", None) is None)
server._library_key = server.documents_key(str(docs))
check("once it is indexed: a new version, so the old answer is not served", server._answer_key("q", None) not in (None, key))

print("\nall passed" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
