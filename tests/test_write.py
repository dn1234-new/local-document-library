"""Offline check of written answers (config.ANSWER_MODE = "write"). No Ollama: a fake chat model
and a fake embedder.   python tests/test_write.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("RAG_TRACE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import embedder  # noqa: E402
import rag  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

embedder.embed_texts = lambda texts: [np.ones(8, dtype=np.float32) for _ in texts]
rag.embed_texts = embedder.embed_texts
rag._embed_query = lambda text: np.ones(8, dtype=np.float32)
rag.CACHE = Path(tempfile.mkdtemp())

failures = 0
calls = []


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def fake(write_reply, support=True):
    """A fake chat model: the write step returns write_reply, the support check returns `support`."""
    def ask(prompt, stage="chat"):
        calls.append(stage)
        if stage == "write":
            return write_reply if isinstance(write_reply, str) else json.dumps(write_reply)
        if stage == "support":
            return json.dumps({"supported": support(prompt) if callable(support) else support})
        if stage == "pick":
            return json.dumps({"choice": 1})
        return json.dumps({"query": "x"})
    rag.ask = ask
    calls.clear()


S = [{"text": "A student must be under age 24 at the end of the year."},
     {"text": "The student must be younger than you or your spouse."},
     {"text": "The standard deduction for single filers is $15,750."}]

fake({"sentences": [{"text": "A student must be under 24 at the end of the year [1].", "passages": [1]}]})
w = rag.write_answer("How old can a student be?", S)
check("supported sentence is kept", len(w["kept"]) == 1 and not w["dropped"], w)
check("citation marks are removed from the text", "[1]" not in w["kept"][0]["text"], w["kept"])
check("the cited passage becomes evidence", w["used"] == [S[0]], w["used"])

fake({"answers": False, "sentences": [{"text": "Files must be filed by April 15.", "passages": [3]}]})
w = rag.write_answer("reindex the files in data", S)
check("relevance check: 'answers' false means no answer, even with sentences",
      w["none"] and w["irrelevant"] and not w["kept"], w)
check("relevance check needs no support calls", calls == ["write"], calls)

fake({"answers": True, "sentences": [{"text": "A student must be under 24 at the end of the year.", "passages": [1]}]})
w = rag.write_answer("How old can a student be?", S)
check("'answers' true keeps a supported answer", len(w["kept"]) == 1 and not w["none"], w)

fake({"answers": "false", "sentences": []})
check("'answers' given as the text false also declines", rag.write_answer("hello there", S)["none"])

fake({"sentences": [{"text": "The deduction is $14,600.", "passages": [3]}]})
w = rag.write_answer("q", S)
check("a number not in the cited passage is dropped", not w["kept"] and "number" in w["dropped"][0]["why"], w)
check("the number guard needs no model call", calls == ["write"], calls)

fake({"sentences": [{"text": "The deduction is $15,750.", "passages": []}]})
w = rag.write_answer("q", S)
check("a sentence citing nothing is dropped", not w["kept"] and w["dropped"][0]["why"] == "cites no passage", w)

fake({"sentences": [{"text": "Students get free housing.", "passages": [2]}]}, support=False)
w = rag.write_answer("q", S)
check("a sentence the passages do not state is dropped", not w["kept"] and "do not state" in w["dropped"][0]["why"], w)

fake({"sentences": [{"text": "The student must be under 24.", "passages": [1, 9]}]})
w = rag.write_answer("q", S)
check("a citation outside the shortlist is ignored", w["kept"] and w["kept"][0]["cites"] == [1], w)

fake({"sentences": []})
w = rag.write_answer("q", S)
check("an empty list means no passage answers", w["none"] and not w["kept"], w)

fake("not json at all")
w = rag.write_answer("q", S)
check("an unreadable reply falls back (not 'none')", not w["none"] and not w["kept"], w)

fake({"sentences": [{"text": f"Point {w}.", "passages": [1]} for w in "abcde"]})
w = rag.write_answer("q", S)
check("at most WRITE_MAX_SENTENCES sentences", len(w["kept"]) == rag.WRITE_MAX_SENTENCES, len(w["kept"]))

check("numbers: 65 in 'age 65 or older'", rag.numbers_supported("You are 65.", ["age 65 or older"]))
check("numbers: 15750 matches 15,750", rag.numbers_supported("It is $15750.", ["is $15,750."]))

# Whole pipeline on a tiny index.
def doc(text, i):
    return Document(page_content=text, metadata={"chunk_id": f"a.pdf:c{i}", "source_file": "a.pdf", "page": 2})


chunks = [doc("Refunds are paid within five days of the request. Members book classes online.", 0),
          doc("A member may cancel a class up to two hours before it starts.", 1)]
ix = rag.Index(chunks, {}, vectors=np.ones((len(chunks), 8), dtype=np.float32))
rag.ANSWER_MODE = "write"


def first_cite(prompt):
    return True


opts = {}


def pipeline_ask(write_text, cite_pick):
    def ask(prompt, stage="chat"):
        calls.append(stage)
        if stage == "write":
            lines = [ln for ln in prompt.splitlines() if ln.startswith("[")]
            n = next(int(ln[1:ln.index("]")]) for ln in lines if cite_pick in ln)
            return json.dumps({"sentences": [{"text": write_text, "passages": [n]}]})
        if stage == "support":
            return json.dumps({"supported": True})
        if stage == "pick":
            return json.dumps({"choice": 1})
        return json.dumps({"query": "refund"})
    rag.ask = ask
    calls.clear()


pipeline_ask("Refunds are paid within five days.", "Refunds are paid")
r = rag.answer_question(ix, "How long do refunds take?")
check("pipeline: written answer returned", r["status"] == "answered" and r["answer_mode"] == "write", r.get("status"))
check("pipeline: answer is the written text", r["answer"] == "Refunds are paid within five days.", r.get("answer"))
cited = [e for e in r["evidence"] if e.get("cited")]
check("pipeline: cited evidence is word for word with file and page",
      cited and cited[0]["quote"].startswith("Refunds are paid") and cited[0]["file"] == "a.pdf" and cited[0]["page"] == 3,
      cited)
check("pipeline: no pick call when the written answer is supported", "pick" not in calls, calls)

pipeline_ask("Refunds take 30 days.", "Refunds are paid")
r = rag.answer_question(ix, "How long do refunds take?")
check("pipeline: unsupported answer falls back to a quoted passage",
      r["status"] == "answered" and r["answer_mode"] == "quote" and r["write_fallback"] and "pick" in calls, (r.get("answer_mode"), calls))

row = "FEES | Plan: Basic; Monthly fee: $20"
ix2 = rag.Index([doc("Members pay a monthly fee.\n" + row, 5)], {}, vectors=np.ones((1, 8), dtype=np.float32))
pipeline_ask("The basic plan costs $20 a month.", "FEES |")
r = rag.answer_question(ix2, "What is the monthly fee for the basic plan?")
check("a written answer resting on a table row is replaced by the row, word for word",
      r["status"] == "answered" and r["answer"] == row and r["table_row_quoted"] and not r["write_fallback"]
      and "pick" not in calls, (r.get("answer"), calls))

rag.ANSWER_MODE = "quote"
pipeline_ask("unused", "Refunds are paid")
r = rag.answer_question(ix, "How long do refunds take?")
check("quote mode: no write call, answer is a passage word for word",
      "write" not in calls and r["answer_mode"] == "quote" and not r["write_fallback"], calls)

try:
    import server
    rag.ANSWER_MODE = "write"
    pipeline_ask("Refunds are paid within five days.", "Refunds are paid")
    text = server.format_result(rag.answer_question(ix, "How long do refunds take?"))
    check("chat server shows the answer and its page; the quotes only when asked for",
          text.startswith("Refunds are paid within five days.") and "**Evidence**" not in text
          and "Sources: a.pdf, page 3" in text, text)
    server.SHOW_EVIDENCE = True
    text = server.format_result(rag.answer_question(ix, "How long do refunds take?"))
    server.SHOW_EVIDENCE = False
    check("RAG_SHOW_EVIDENCE=1: the evidence under every answer, as before",
          text.startswith("Refunds are paid within five days.") and "**Evidence**" in text and "a.pdf, page 3" in text, text)
except ImportError as exc:
    print(f"SKIP  chat server format ({exc})")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
