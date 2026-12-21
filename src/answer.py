"""Ask one question against the documents in data/ (one collection) or collections/ (several, #6).

Usage (from the project root, with Ollama running):
    python src/answer.py data "What is the refund policy?"
    python src/answer.py collections "What is the exit load?"          # picks the collection
    python src/answer.py collections "@physics What is a Zener diode?"  # names it
If the system needs a detail, it asks you once and answers with your reply.
If the documents have no answer, it offers to search online (TinySearch).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from library import open_library  # noqa: E402
import tracer  # noqa: E402
import websearch  # noqa: E402
from rag import ask, parse  # noqa: E402


def where(e):
    if e.get("url"):   # a saved web page (src/webimport.py)
        return f"{e['file']} ({e['url']}, fetched {e.get('fetched')})"
    page = f", {e['where']}" if e.get("where") else (f", page {e['page']}" if e.get("page") else "")
    return f"{e['file']}{page}"


def show(result):
    if result.get("answer_mode") == "summary":   # a chapter summary (src/summary.py)
        print(result["answer"])
        print("\n" + result["evidence_text"])
        return True
    if result.get("answer_mode") == "outline":   # a whole-document question (src/outline.py)
        print(result["answer"])
        return result["status"] == "answered"
    if result["status"] == "answered" and result.get("answer_mode") == "write":
        cited = [e for e in result["evidence"] if e.get("cited")]
        others = [e for e in result["evidence"] if not e.get("cited")]
        print(result["answer"])
        if result.get("diagram"):
            print("\nDiagram (Mermaid code, drawn by the model; not checked):\n" + result["diagram"])
        print("\nEvidence (copied word for word from the documents):")
        for e in cited:
            print(f"  - ({where(e)}) {e['quote']}")
        dropped = result.get("written", {}).get("dropped") or []
        if dropped:
            print(f"\n{len(dropped)} sentence(s) left out because the passages do not support them.")
        if result.get("polarity_differs"):
            print("\nNote: the passages disagree (some say NOT or no). Please read them before relying on the answer.")
        if others:
            print("\nOther close passages:")
            for e in others:
                print(f"  - ({where(e)}, similarity {e['score']}) {e['quote'][:300]}")
        return True
    if result["status"] == "answered":
        best, others = result["evidence"][0], result["evidence"][1:]
        print(result["answer"])
        print(f"\nSource: {where(best)}  [similarity {best['score']}, found word for word]")
        if result.get("polarity_differs"):
            print("\nNote: the passages below disagree (some say NOT or no). Please read them before relying on the answer.")
        if others:
            print("\nOther close passages:")
            for e in others:
                print(f"  - ({where(e)}, similarity {e['score']}) {e['quote'][:300]}")
        return True
    if result["status"] == "clarify":
        print("The documents give different answers depending on a detail you didn't mention.")
        for e in result["evidence"]:
            print(f"  - ({where(e)}) {e['quote'][:300]}")
    else:
        print("I could not find an answer to this in the documents.")
        if result["evidence"]:
            print("\nClosest passages (these do not answer the question):")
            for e in result["evidence"]:
                print(f"  - ({where(e)}) {e['quote'][:300]}")
    return False


def ask_user(prompt):
    """input(), but no question when nothing can answer it (a script or a pipe): returns ""."""
    if not sys.stdin.isatty():
        return ""
    try:
        return input(prompt)
    except EOFError:
        return ""


def offer_web_search(question, about=""):
    reply = ask_user("\nDo you want me to search online? (y/N): ").strip().lower()
    if reply not in ("y", "yes"):
        return
    query = websearch.web_query(question, [], about, ask, parse)
    print(f"\nSearching online for: {query}")
    pages = websearch.search_web(query)
    if not pages:
        print(f"The web search failed: {websearch.last_error}" if websearch.last_error else "The web search found no pages.")
        return
    print("\nSummary (written by the model from web pages, NOT from your documents, not verified):")
    print(websearch.summarize(question, pages))
    print("\nSources:")
    for i, p in enumerate(pages, 1):
        print(f"  [{i}] {p['title']} - {p['url']}")
    print("\nExcerpts (check these before relying on the summary):")
    for i, p in enumerate(pages, 1):
        print(f"\n[{i}] {p['title']}\n{p['text'][:1200].strip()}")


data_dir, question = sys.argv[1], sys.argv[2]
tracer.SOURCE = "cli"
library = open_library(data_dir)   # data/ = one collection; collections/ = several (#6)

_t = time.perf_counter()
result = library.answer(question)
_took = time.perf_counter() - _t
if result.get("collection") and len(library.names) > 1:
    print(f"[collection: {result['collection']}]")
if result.get("trace_id") and tracer.ENABLED:
    print(f"[trace: {result['trace_id']}  (python src/trace_show.py {result['trace_id'][:6]})]")
shown_ok = show(result)
print(f"\nAnswered in {_took:.1f} s")
if not shown_ok:
    if result["status"] == "clarify" and result.get("clarifying_question"):
        extra = ask_user(f"\n{result['clarifying_question']} (press Enter to skip): ").strip()
        if extra:
            print()
            result = library.answer(question, extra_context=extra)
            if show(result):
                sys.exit(0)
    if result["status"] != "answered" and result.get("answer_mode") != "outline":
        index = library.index_for(question)
        offer_web_search(question, index.about_for(index.retrieve(question)))
