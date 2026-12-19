"""Offline checks for the trace log (#9): src/tracer.py, its use in library/rag, and trace_show.py.
No Ollama: a fake embedder, a fake chat model and temporary folders.   python tests/test_trace.py
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import threading
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import embedder  # noqa: E402
import ingest  # noqa: E402
import library  # noqa: E402
import meter  # noqa: E402
import rag  # noqa: E402
import trace_show  # noqa: E402
import tracer  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def fake_vec(text: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().replace("?", " ").replace(".", " ").split():
        v[zlib.crc32(w.encode()) % dim] += 1.0
    v[0] += 0.01
    return v


class Reply:   # what the chat client returns: text plus token counts
    def __init__(self, content):
        self.content = content
        self.usage_metadata = {"input_tokens": 100, "output_tokens": 5}


CHOICE = {"value": 1}


def fake_ask(prompt, stage="chat"):
    if CHOICE["value"] == "boom" and stage == "pick":
        raise ConnectionError("Ollama is not running")
    reply = Reply(json.dumps({"choice": CHOICE["value"], "query": "custodian fees client"}))
    meter.record(stage, reply)
    return reply.content


embedder.embed_texts = lambda texts: [fake_vec(t) for t in texts]
rag._embed_query = fake_vec          # the real call inside the traced rag.embed_query
rag.embed_texts = embedder.embed_texts
rag.ask = fake_ask
tmp = Path(tempfile.mkdtemp())
ingest.CACHE = rag.CACHE = tmp / "cache"
ingest.STORE_DIR = tmp / "store"
for mod in (rag, ingest):
    mod.STORE = "memory"
tracer.TRACE_FILE = tmp / "logs" / "traces.jsonl"
tracer.ENABLED = True
tracer.SOURCE = "test"

lib_dir = tmp / "collections"
texts = {
    "physics": "A zener diode regulates voltage. Semiconductors have holes and electrons.",
    "investing": "Custodian fees are paid by the client. The portfolio manager charges a fixed management fee.",
}
for name, body in texts.items():
    (lib_dir / name).mkdir(parents=True)
    (lib_dir / name / f"{name}.txt").write_text("\n\n".join([body] * 3), encoding="utf-8")
lib = library.open_library(str(lib_dir))


def lines():
    return tracer.read_all()


# 1. one answer, one line
res = lib.answer("Who pays the custodian fees?")
tr = lines()
check("one answer writes one trace line", len(tr) == 1, str(len(tr)))
t = tr[-1]
check("the result carries the id of its trace", res.get("trace_id") == t["trace_id"])
check("question, source and outcome are recorded",
      t["question"] == "Who pays the custodian fees?" and t["source"] == "test" and t["status"] == res["status"])
check("collection and route are recorded", t["collection"] == res["collection"] and t["route"]["how"] in ("score", "all"))
names = [s["name"] for s in t["spans"]]
for step in ("route", "embed_query", "retrieve", "score_units", "pick"):
    check(f"step '{step}' is in the trace", step in names, str(names))
check("every step has a start and a duration", all("start_ms" in s and "ms" in s for s in t["spans"]))
pick = next(s for s in t["spans"] if s["name"] == "pick")
check("the pick step carries its tokens", pick.get("tokens") == {"input": 100, "output": 5}, str(pick.get("tokens")))
check("the answer's file and page are recorded (a .txt file has no page)",
      t.get("answer_file") == "investing.txt" and "answer_page" in t, str(t.get("answer_file")))
check("the shortlist the model saw is recorded", t["attempts"] and t["attempts"][0]["shortlist"]
      and t["attempts"][0]["picked"] == 1)
check("total time is recorded", t["total_ms"] >= max(s["start_ms"] + s["ms"] for s in t["spans"]) - 1)
check("the question is embedded once per answer (routing, search and scoring share it)",
      names.count("embed_query") == 1, f"{names.count('embed_query')} calls")

# 2. "none answers" -> a rewrite step and a second attempt
CHOICE["value"] = 0
lib.answer("Who pays the custodian fees?", collection="investing")
t = lines()[-1]
names = [s["name"] for s in t["spans"]]
check("a rewrite is a step of its own, with the new query", "rewrite" in names and
      next(s for s in t["spans"] if s["name"] == "rewrite")["attrs"].get("query") == "custodian fees client")
import config  # noqa: E402
self_correct = config.SELF_CORRECT and config.ANSWER_MODE == "write" and config.PICK_FROM
attempts = 1 + (config.SELF_CORRECT_REWRITES if self_correct else config.MAX_REWRITES)
check("each search attempt is listed", len(t["attempts"]) == attempts and t["status"] == "unsure",
      f"{len(t['attempts'])} {t['status']}")
check("an explicit collection is recorded", t["asked_collection"] == "investing" and t["route"]["how"] == "chosen")

# 3. an error: recorded, then raised
CHOICE["value"] = "boom"
raised = False
try:
    lib.answer("Who pays the custodian fees?", collection="investing")
except ConnectionError:
    raised = True
t = lines()[-1]
check("an error still reaches the caller", raised)
check("an error is traced with the step that failed",
      t["status"] == "error" and t["failed_step"] == "pick" and "Ollama is not running" in t["error"], str(t.get("failed_step")))
CHOICE["value"] = 1

# 4. searching all collections: the combined index is built once and shows as a step
library.ROUTE_MARGIN = 10.0
lib.answer("fee")
lib.answer("fee")
t1, t2 = lines()[-2:]
check("search-all is recorded as the route", t1["collection"] == library.ALL and t1["route"]["how"] == "all")
check("building the combined index shows once, the first time",
      "build_all_index" in [s["name"] for s in t1["spans"]] and "build_all_index" not in [s["name"] for s in t2["spans"]])
library.ROUTE_MARGIN = 0.06

# 5. preset (the chat server's follow-up rewrite) goes into the next trace only
tracer.preset(typed_question="and who pays it?", condensed=True, condense_ms=12.0, condense_tokens=40)
lib.answer("Who pays the custodian fees?")
lib.answer("Who pays the custodian fees?")
t1, t2 = lines()[-2:]
check("the conversation rewrite is in the next trace", t1.get("typed_question") == "and who pays it?" and t1.get("condensed"))
check("and not in the one after", "typed_question" not in t2)

# 6. threads do not mix their traces
before = len(lines())
errs = []


def worker(q):
    try:
        lib.answer(q)
    except Exception as e:   # noqa: BLE001
        errs.append(e)


th = [threading.Thread(target=worker, args=(q,)) for q in ["Who pays the custodian fees?", "What does a zener diode regulate?"] * 3]
for x in th:
    x.start()
for x in th:
    x.join()
new = lines()[before:]
check("six questions in threads write six traces", len(new) == 6 and not errs, f"{len(new)} {errs}")
check("each thread's trace holds only its own steps",
      all(sum(1 for s in t["spans"] if s["name"] == "route") == 1 for t in new))

# 7. switched off
tracer.ENABLED = False
n = len(lines())
res = lib.answer("Who pays the custodian fees?")
check("RAG_TRACE=0: nothing is written", len(lines()) == n)
check("RAG_TRACE=0: answers still work", res["status"] in ("answered", "clarify", "unsure"))
tracer.ENABLED = True

# 8. no trace started (rag.answer_question called directly): steps are skipped quietly
n = len(lines())
rag.answer_question(lib.indexes["physics"], "What does a zener diode regulate?")
check("answer_question alone writes no trace and does not fail", len(lines()) == n)

# 9. a bad line in the file is skipped
with tracer.TRACE_FILE.open("a", encoding="utf-8") as f:
    f.write("not json\n")
check("an unreadable line is skipped", len(lines()) == n)

# 10. trace_show
for args in ([], ["2"], [lines()[0]["trace_id"][:6]], ["--list", "5"], ["--errors"]):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            trace_show.main(args)
        ok = bool(out.getvalue().strip())
    except SystemExit as e:
        ok = False
        out.write(str(e))
    check(f"trace_show {' '.join(args) or '(last)'} prints", ok, out.getvalue()[:200])
out = io.StringIO()
with contextlib.redirect_stdout(out):
    trace_show.main([lines()[0]["trace_id"][:6]])
check("trace_show shows steps, shortlist and outcome",
      all(w in out.getvalue() for w in ("Steps:", "ranked sentences", "Outcome:")), out.getvalue()[:300])

if "-v" in sys.argv:
    trace_show.main([lines()[0]["trace_id"][:6]])
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
