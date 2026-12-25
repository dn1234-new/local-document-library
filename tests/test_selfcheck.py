"""Offline check of the self-correcting loop (src/selfcheck.py). No Ollama: fake chat model, fake grader
and fake embedder.   python tests/test_selfcheck.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("RAG_TRACE", "0")
os.environ["RAG_SELF_CORRECT"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import embedder  # noqa: E402
import rag  # noqa: E402
import selfcheck  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

embedder.embed_texts = lambda texts: [np.ones(8, dtype=np.float32) for _ in texts]
rag.embed_texts = embedder.embed_texts
rag._embed_query = lambda text: np.ones(8, dtype=np.float32)
rag.CACHE = Path(tempfile.mkdtemp())
rag.ANSWER_MODE = "write"

failures = 0
calls, prompts, graded = [], [], []


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def fake(relevant=None, writes=None, useful="yes", grader=True, query="refund rules"):
    """Fake models. `writes`: list of write replies, used in turn (the last one repeats).
    `grader`: the support checker's verdict (True/False, a function of the claim, or None = unavailable)."""
    queue = list(writes or [])

    def ask(prompt, stage="chat"):
        calls.append(stage)
        prompts.append((stage, prompt))
        if stage == "grade_relevance":
            return relevant if isinstance(relevant, str) else json.dumps({"relevant": relevant})
        if stage == "write":
            reply = queue.pop(0) if len(queue) > 1 else queue[0]
            return json.dumps(reply)
        if stage == "grade_useful":
            return json.dumps({"useful": useful})
        if stage == "support":
            return json.dumps({"supported": True})
        if stage == "pick":
            return json.dumps({"choice": 1})
        return json.dumps({"query": query})

    def ask_grader(document, claim):
        calls.append("grader")
        graded.append((document, claim))
        return grader(claim) if callable(grader) else grader

    rag.ask = ask
    rag.ask_grader = ask_grader
    calls.clear(), prompts.clear(), graded.clear()


S = [{"text": "Refunds are paid within five days of the request."},
     {"text": "The gym opens at 6 a.m. on weekdays."},
     {"text": "A member may cancel a class up to two hours before it starts."}]
ONE = {"answers": True, "sentences": [{"text": "Refunds are paid within five days.", "passages": [1]}]}

# 1. Passage grading
fake(relevant=[1, 3], writes=[ONE])
w = selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
write_prompt = next(p for s, p in prompts if s == "write")
check("only passages graded relevant reach the writer",
      "Refunds are paid" in write_prompt and "6 a.m." not in write_prompt and "cancel a class" in write_prompt, write_prompt)
check("the grades are recorded", w["selfcheck"]["relevant"] == [1, 3] and w["selfcheck"]["useful"] == "yes", w["selfcheck"])
check("a supported, useful answer is kept", len(w["kept"]) == 1 and not w["none"] and not w["partial"], w)

fake(relevant=[], writes=[ONE])
w = selfcheck.write_checked("What is the capital of France?", S, selfcheck.Budget())
check("no relevant passage = no match, and no write call", w["none"] and "write" not in calls, calls)

fake(relevant="not json at all", writes=[ONE])
w = selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
check("an unreadable relevance grade keeps every passage (fails open)",
      w["selfcheck"]["relevant"] is None and "6 a.m." in next(p for s, p in prompts if s == "write"), w["selfcheck"])

fake(relevant=[1], writes=[ONE])
selfcheck.write_checked("How long do refunds take?", S[:1], selfcheck.Budget())
check("a single passage is not graded (the writer's own check is enough)", "grade_relevance" not in calls, calls)

# 2. Support check by a different model
fake(relevant=[1, 2, 3], writes=[ONE])
selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
check("support is checked by the grader model, not the chat model",
      "grader" in calls and "support" not in calls and graded[0][1] == "Refunds are paid within five days.", calls)
check("the grader sees only the cited passage", graded[0][0] == S[0]["text"], graded)

fake(relevant=[1, 2, 3], writes=[ONE], grader=None)
selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
check("grader unavailable: the chat model checks support instead", "support" in calls, calls)

# 3. Regenerate after a rejected sentence
BAD = {"answers": True, "sentences": [{"text": "Refunds are paid within five days.", "passages": [1]},
                                      {"text": "Refunds are paid in cash.", "passages": [1]}]}
fake(relevant=[1, 2, 3], writes=[BAD, ONE], grader=lambda c: "cash" not in c)
w = selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
writes = [p for s, p in prompts if s == "write"]
check("a rejected sentence makes the writer try once more", len(writes) == 2 and w["selfcheck"]["regenerated"], calls)
check("the second try is told which sentence failed and why",
      '"Refunds are paid in cash."' in writes[1] and "do not state it" in writes[1], writes[1][-300:])
check("the cleaner attempt is kept", [k["text"] for k in w["kept"]] == ["Refunds are paid within five days."]
      and not w["dropped"], w)
check("the first attempt is kept in the trace", w["selfcheck"]["first_attempt"]["dropped"], w["selfcheck"])

WORSE = {"answers": True, "sentences": [{"text": "Refunds come in cash.", "passages": [1]}]}
fake(relevant=[1, 2, 3], writes=[BAD, WORSE], grader=lambda c: "cash" not in c)
w = selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
check("a worse second attempt is not used", [k["text"] for k in w["kept"]] == ["Refunds are paid within five days."], w)

fake(relevant=[1, 2, 3], writes=[ONE])
selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
check("no regeneration when every sentence passed", calls.count("write") == 1, calls)

# 4. Usefulness grade
fake(relevant=[1, 2, 3], writes=[ONE], useful="no")
w = selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
check("'not useful' counts as no match", w["none"] and not w["kept"] and w["not_useful"], w)
fake(relevant=[1, 2, 3], writes=[ONE], useful="partly")
w = selfcheck.write_checked("How long do refunds take and how are they paid?", S, selfcheck.Budget())
check("'partly' keeps the answer and marks it partial", w["kept"] and w["partial"], w)
fake(relevant=[1, 2, 3], writes=[ONE], useful="maybe?")
w = selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget())
check("an unreadable usefulness grade keeps the answer", w["kept"] and not w["partial"], w)

# 5. Budget
fake(relevant=[1, 2, 3], writes=[BAD, ONE], grader=lambda c: "cash" not in c)
w = selfcheck.write_checked("How long do refunds take?", S, selfcheck.Budget(limit=4))
check("past the budget, optional steps are skipped (no regeneration, no usefulness grade)",
      calls.count("write") == 1 and "grade_useful" not in calls and w["kept"], calls)

# 6. Whole pipeline: a failed grade rewrites the query, later rewrites see what was tried
def doc(text, i):
    return Document(page_content=text, metadata={"chunk_id": f"a.pdf:c{i}", "source_file": "a.pdf", "page": 2})


ix = rag.Index([doc("Refunds are paid within five days of the request. Members book classes online.", 0),
                doc("A member may cancel a class up to two hours before it starts.", 1)],
               {}, vectors=np.ones((2, 8), dtype=np.float32))
fake(relevant=[], writes=[ONE])
r = rag.answer_question(ix, "How long do refunds take?")
check("no relevant passage on every attempt: up to SELF_CORRECT_REWRITES rewrites, then unsure",
      r["status"] == "unsure" and r["rewrites"] == config.SELF_CORRECT_REWRITES, (r["status"], r["rewrites"]))
rewrites = [p for s, p in prompts if s in ("rewrite", "rewrite_large")]
check("cascade: the first rewrite is the 'rewrite' stage, the second runs as 'rewrite_large'",
      [s for s, _ in prompts if s.startswith("rewrite")] == ["rewrite", "rewrite_large"], [s for s, _ in prompts])
check("the first rewrite prompt is unchanged; the second lists the queries already tried",
      "already tried" not in rewrites[0] and "already tried" in rewrites[1] and "refund rules" in rewrites[1], rewrites)

fake(relevant=[1, 2], writes=[ONE], useful="partly")
r = rag.answer_question(ix, "How long do refunds take?")
check("pipeline: a partial answer is answered and marked", r["status"] == "answered" and r["partial"], r.get("status"))
check("pipeline: the loop's grades are in the trace", r["trace"][0].get("selfcheck", {}).get("useful") == "partly",
      r["trace"][0].get("selfcheck"))

try:
    import server
    text = server.format_result(r)
    check("the chat window does not show a partial-answer note (the grade proved unreliable)",
          "only part of the question" not in text and text.startswith("Refunds are paid"), text)
except ImportError as exc:
    print(f"SKIP  chat server format ({exc})")

# 7. The switch: RAG_SELF_CORRECT=0 is the path before (chat model checks support, one rewrite, no grades)
config.SELF_CORRECT = False
fake(relevant=[1, 2], writes=[ONE])
r = rag.answer_question(ix, "How long do refunds take?")
check("switch off: no grading steps, the chat model checks support",
      r["status"] == "answered" and not {"grade_relevance", "grade_useful", "grader"} & set(calls) and "support" in calls, calls)
fake(relevant=[1, 2], writes=[{"answers": False, "sentences": []}])
r = rag.answer_question(ix, "How long do refunds take?")
check("switch off: one rewrite as before", r["rewrites"] == config.MAX_REWRITES, r["rewrites"])
config.SELF_CORRECT = True

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
