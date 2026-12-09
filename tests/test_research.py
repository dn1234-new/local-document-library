"""Offline check of multi-agent research (src/research.py). No Ollama: fake chat model, fake grader,
fake answer pipeline (and one run through the real pipeline with a fake embedder).
    python tests/test_research.py
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

os.environ["RAG_TRACE"] = "0"
os.environ["RAG_PARALLEL"] = "4"   # gatherers side by side, as on a Mac with OLLAMA_NUM_PARALLEL=4
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
config.RESEARCH_PARALLEL_PARTS = True
import embedder  # noqa: E402
import meter  # noqa: E402
import rag  # noqa: E402
import research  # noqa: E402
import skills  # noqa: E402
import tracer  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

research.RUN_DIR = Path(tempfile.mkdtemp())
config.AUTO_WEB = False   # no web in the offline test (one case switches a fake web on)

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({str(detail)[:400]})" if detail and not ok else ""))


class Reply:
    def __init__(self, content):
        self.content = content
        self.usage_metadata = {"input_tokens": 100, "output_tokens": 10}


# ---------- fakes ----------

EV = {   # what the answer pipeline returns per sub-question
    "What are the refund rules?": ("answered", "Refunds are paid within 5 days.", [
        {"quote": "Refunds are paid within 5 days of the request.", "file": "gym.pdf", "page": 2, "cited": True},
        {"quote": "The gym opens at 6 a.m.", "file": "gym.pdf", "page": 1}]),
    "What are the cancellation rules?": ("answered", "Classes can be cancelled 2 hours before.", [
        {"quote": "A member may cancel a class up to 2 hours before it starts.", "file": "gym.pdf", "page": 3, "cited": True},
        {"quote": "Refunds are paid within 5 days of the request.", "file": "gym.pdf", "page": 2, "cited": True}]),
    "What fee applies to a late cancellation?": ("unsure", None, [
        {"quote": "The gym opens at 6 a.m.", "file": "gym.pdf", "page": 1}]),
    "Which membership plans exist?": ("clarify", None, [
        {"quote": "Basic members pay 20 dollars a month.", "file": "gym.pdf", "page": 4},
        {"quote": "Premium members pay 35 dollars a month.", "file": "gym.pdf", "page": 4}]),
    "What does the handbook say about late fees?": ("answered", "Late cancellations cost 10 dollars.", [
        {"quote": "A late cancellation costs 10 dollars.", "file": "gym.pdf", "page": 5, "cited": True}]),
}
log = {"asked": [], "stages": [], "prompts": {}, "threads": set(), "graded": []}
PLAN = {"simple": False, "questions": ["What are the refund rules?", "What are the cancellation rules?",
                                       "What fee applies to a late cancellation?", "Which membership plans exist?",
                                       "What are the refund rules?", "An extra fifth question beyond the limit?"]}
ANALYSIS = {"agree": [{"point": "refunds in 5 days", "quotes": ["Q1", "Q99"]}],
            "conflict": [{"point": "Basic and Premium prices differ", "quotes": ["Q3", "Q4"]},
                         {"point": "made up", "quotes": ["Q42"]}],
            "gaps": ["What does the handbook say about late fees?", "What are the refund rules?"]}
REPORT = {"sections": [
    {"heading": "Refunds", "sentences": [
        {"text": "Refunds are paid within 5 days [Q1].", "quotes": ["Q1"]},
        {"text": "Refunds are paid within 3 days.", "quotes": ["Q1"]},              # number not in the quote
        {"text": "Refunds are paid in cash.", "quotes": ["Q1"]},                    # the grader rejects it
        {"text": "Refunds are always quick.", "quotes": ["Q77"]}]},                 # unknown quote id
    {"heading": "Cancelling", "sentences": [
        {"text": "A class can be cancelled up to 2 hours before it starts.", "quotes": ["Q2"]},
        {"text": "A late cancellation costs 10 dollars.", "quotes": ["Q5"]}]},
    {"heading": "Plans", "sentences": [
        {"text": "Basic costs 20 dollars a month and Premium 35.", "quotes": ["Q3", "Q4"]}]}]}
model = {"plan": PLAN, "analysis": ANALYSIS, "report": REPORT, "slow": 0.0}


def fake_answer(index, question, extra_context=None):
    meter.reset()   # as the real pipeline does
    log["asked"].append(question)
    log["threads"].add(threading.current_thread().name)
    time.sleep(model["slow"])
    meter.record("write", Reply("{}"))
    if question == "Will this part go boom?":
        raise RuntimeError("index broke")
    status, answer, ev = EV.get(question, ("unsure", None, []))
    return {"status": status, "answer": answer, "evidence": ev,
            "clarifying_question": "Basic or Premium?" if status == "clarify" else None}


def fake_ask(prompt, stage="chat"):
    log["stages"].append(stage)
    log["prompts"][stage] = prompt
    meter.record(stage, Reply("{}"))
    if stage == "research_plan":
        return json.dumps(model["plan"]) if isinstance(model["plan"], dict) else model["plan"]
    if stage == "research_analyze":
        return json.dumps(model["analysis"])
    if stage == "research_write":
        return json.dumps(model["report"])
    return "{}"


def fake_support(claim, cited):
    log["graded"].append((claim, [t for _, t in cited]))
    meter.record("support_grader", Reply("Yes"))
    return "cash" not in claim


class FakeLib:
    def __init__(self, names=("gym",)):
        self.indexes = {n: object() for n in names}
        self.all_index = object()

    def route(self, question, extra_context=None, collection=None):
        if collection in self.indexes:
            return {"collection": collection, "question": question}
        return {"collection": next(iter(self.indexes)) if len(self.indexes) == 1 else research.ALL, "question": question}

    def about(self, name):
        return "a gym's member handbook"


def reset_fakes():
    for k in ("asked", "stages", "graded"):
        log[k].clear()
    log["prompts"].clear()
    log["threads"].clear()
    rag.answer_question = fake_answer
    rag.ask = fake_ask
    rag.check_support = fake_support


real_answer, real_ask, real_support = rag.answer_question, rag.ask, rag.check_support
reset_fakes()

# ---------- 1. a full run ----------
lib = FakeLib()
said = []
st = research.run(lib, "How do refunds and cancellations work at the gym?", depth="standard", progress=said.append)
check("planner: at most 4 parts for standard, duplicates removed",
      st["parts"] == PLAN["questions"][:4], st["parts"])
check("every part is searched, and the analyst's new gap once (a repeated gap is not searched again)",
      sorted(log["asked"]) == sorted(PLAN["questions"][:4] + ["What does the handbook say about late fees?"]), log["asked"])
check("gatherers ran side by side on worker threads", len({t for t in log["threads"] if t.startswith("llm")}) >= 2,
      log["threads"])
check("the same quote found by two parts is kept once",
      [q["quote"] for q in st["quotes"]].count("Refunds are paid within 5 days of the request.") == 1, st["quotes"])
q1 = st["quotes"][0]
check("a quote remembers every part that found it", len(q1["for"]) == 2, q1)
check("an answered part hands back only the cited quotes (not the closest passages)",
      not any(q["quote"] == "The gym opens at 6 a.m." for q in st["quotes"]), st["quotes"])
check("a part the documents answer per case (clarify) hands back each case",
      sum("members pay" in q["quote"] for q in st["quotes"]) == 2, st["quotes"])
an = st["steps"]["analyze"]
check("analyst: quote ids it made up are dropped",
      an["agree"] == [{"point": "refunds in 5 days", "quotes": ["Q1"]}] and len(an["conflict"]) == 1, an)
check("writer: sees the quotes with ids and the data rule", "[Q1] Refunds are paid" in log["prompts"]["research_write"]
      and rag.DATA_RULE in log["prompts"]["research_write"], log["prompts"]["research_write"][:300])
check("writer: told where quotes disagree", "Basic and Premium prices differ" in log["prompts"]["research_write"])
kept = [s["text"] for sec in st["steps"]["check"]["sections"] for s in sec["sentences"]]
dropped = {d["text"]: d["why"] for d in st["steps"]["check"]["dropped"]}
check("checker keeps supported sentences (citation marks taken out of the text)",
      kept == ["Refunds are paid within 5 days.", "A class can be cancelled up to 2 hours before it starts.",
               "A late cancellation costs 10 dollars.", "Basic costs 20 dollars a month and Premium 35."], kept)
check("checker drops a number the quotes do not have (no model call)",
      dropped.get("Refunds are paid within 3 days.") == "a number is not in the cited quotes"
      and not any("3 days" in c for c, _ in log["graded"]), dropped)
check("checker drops a sentence the grader rejects", dropped.get("Refunds are paid in cash.") == "the cited quotes do not state it")
check("checker drops a sentence citing an unknown quote", dropped.get("Refunds are always quick.") == "cites no quote")
check("the grader sees only the quotes a sentence cites",
      ("Basic costs 20 dollars a month and Premium 35.",
       ["Basic members pay 20 dollars a month.", "Premium members pay 35 dollars a month."]) in log["graded"], log["graded"])
rep = st["report"]
check("report: headings, sentences with quote ids, quotes with file and page",
      "## Refunds" in rep and "Refunds are paid within 5 days. [Q1]" in rep
      and '**Q1** (gym.pdf, page 2): "Refunds are paid within 5 days' in rep, rep)
check("report: lists the parts the documents do not answer",
      "## Not found in the documents" in rep and "- What fee applies to a late cancellation?" in rep, rep)
check("report: says sentences were left out", "3 sentence(s) of the draft were left out" in rep, rep)
check("report: shows the conflict with its quotes", "Basic and Premium prices differ [Q3, Q4]" in rep, rep)
check("status done, report file written",
      st["status"] == "done" and Path(st["path"]).read_text().startswith("# Research:"), st["status"])
saved = json.loads(research.state_path(st["run_id"]).read_text())
check("blackboard state.json has every step", set(saved["steps"]) >= {"plan", "gather", "analyze", "gather_gaps", "web",
                                                                      "write", "check"}, list(saved["steps"]))
n_calls = len(log["stages"]) + len(log["asked"]) + len(log["graded"])
check("token meter: every model call of the run is counted, gatherers' included",
      st["tokens"]["calls"] == n_calls, (st["tokens"]["calls"], n_calls))
check("progress lines name the steps", any("Planning" in s for s in said) and any("Checking" in s for s in said), said)

config.RESEARCH_PARALLEL_PARTS = False
reset_fakes()
research.run(lib, "How do refunds and cancellations work at the gym?")
check("default: parts are searched one after another, in this thread",
      log["threads"] == {threading.current_thread().name}, log["threads"])
config.RESEARCH_PARALLEL_PARTS = True

# ---------- 2. resume ----------
reset_fakes()
st2 = research.run(lib, "", run_id=st["run_id"])
check("resume: a finished run does no work again", not log["asked"] and not log["stages"], (log["asked"], log["stages"]))
check("resume: same report", st2["report"].split("\nRun ")[0] == st["report"].split("\nRun ")[0])

partial = research.load(st["run_id"])
for k in ("write", "check"):
    partial["steps"].pop(k)
partial["status"] = "stopped"
research.save(partial)
reset_fakes()
st3 = research.run(lib, "", run_id=st["run_id"])
check("resume after a stop: only the missing steps run",
      log["stages"] == ["research_write"] and not log["asked"] and st3["status"] == "done", log["stages"])
try:
    research.run(lib, "", run_id="../../etc")
    check("a run id cannot leave the research folder", False)
except ValueError:
    check("a run id cannot leave the research folder", True)

# ---------- 3. simple question: answered directly ----------
reset_fakes()
model["plan"] = {"simple": True, "questions": []}
st = research.run(lib, "What are the refund rules?")
check("simple question: one normal answer, no analyst, writer or checker",
      st["mode"] == "single" and log["asked"] == ["What are the refund rules?"]
      and log["stages"] == ["research_plan"], (log["asked"], log["stages"]))
check("simple question: report has the answer and its quote",
      "Refunds are paid within 5 days." in st["report"] and "**Q1** (gym.pdf, page 2)" in st["report"], st["report"])
reset_fakes()
model["plan"] = "this is not json"
st = research.run(lib, "What are the refund rules?")
check("an unreadable plan counts as simple (answered directly)", st["mode"] == "single")
model["plan"] = PLAN

# ---------- 4. nothing found ----------
reset_fakes()
model["plan"] = {"simple": False, "questions": ["What is the capital of France?", "Who painted the Mona Lisa?"]}
st = research.run(lib, "Compare France's capital and the Mona Lisa's painter")
check("nothing found: status not_found, no writer call, says not found",
      st["status"] == "not_found" and "research_write" not in log["stages"] and "Not found" in st["report"],
      (st["status"], log["stages"]))
model["plan"] = PLAN

# ---------- 5. limits ----------
reset_fakes()
config.RESEARCH_MAX_CALLS = 3
st = research.run(lib, "How do refunds and cancellations work at the gym?")
check("over the call limit: analyst and gap search skipped, writer and checker still run",
      "research_analyze" not in log["stages"] and "research_write" in log["stages"]
      and any("analyst" in s for s in st["skipped"]) and "Skipped to stay within the limits" in st["report"],
      (log["stages"], st["skipped"]))
config.RESEARCH_MAX_CALLS = 150

# ---------- 6. a part that fails does not end the run ----------
reset_fakes()
model["plan"] = {"simple": False, "questions": ["Will this part go boom?", "What are the refund rules?"]}
st = research.run(lib, "Refunds and something broken")
g = {x["question"]: x for x in st["steps"]["gather"]}
check("a failing part is recorded as an error; the others still answer",
      g["Will this part go boom?"]["status"] == "error" and "index broke" in g["Will this part go boom?"]["error"] and st["status"] == "done", g)
model["plan"] = PLAN

# ---------- 7. scope ----------
reset_fakes()
two = FakeLib(("gym", "pool"))
seen_index = []
rag.answer_question = lambda index, q, extra_context=None: (seen_index.append(index), fake_answer(index, q))[1]
st = research.run(two, "How do refunds and cancellations work?", collection="pool")
check("@collection: every part searches that collection", st["scope"] == "pool"
      and set(map(id, seen_index)) == {id(two.indexes["pool"])}, st["scope"])
seen_index.clear()
st = research.run(two, "How do refunds and cancellations work?")
check("no clear collection: every part searches all collections together",
      st["scope"] == research.ALL and set(map(id, seen_index)) == {id(two.all_index)}, st["scope"])
rag.answer_question = fake_answer

# ---------- 8. web for open gaps ----------
import sources  # noqa: E402
import study  # noqa: E402
reset_fakes()
config.AUTO_WEB = True
web_folder = Path(tempfile.mkdtemp())
web_calls = []
real_web, real_pages = study.web_answer, study.add_web_pages
study.web_answer = lambda q, about: (web_calls.append(q), {"query": q, "answer": "x", "sources": [{"url": "https://e.org/a"}]})[1]


def fake_pages(item, folder, by=""):
    item["web_pages"] = ["e.org-a.md"]
    item["web_quote"] = {"quote": "Late cancellations are charged 10 dollars.", "url": "https://e.org/a", "file": "e.org-a.md"}


study.add_web_pages = fake_pages
model["analysis"] = {"agree": [], "conflict": [], "gaps": []}
st = research.run(lib, "How do refunds and cancellations work at the gym?", folder_for=lambda n: web_folder)
check("web: only the parts without quotes are searched on the web",
      web_calls == ["What fee applies to a late cancellation?"], web_calls)
check("web: the page's quote joins the quotes, marked as a web page",
      any(q.get("url") == "https://e.org/a" for q in st["quotes"]) and "a web page, not your documents" in st["report"]
      and st["reload"], st["report"])
check("web: the report says how to undo the added pages", "/library undo gym" in st["report"])
check("web: a part answered from the web is no longer listed as not found",
      "- What fee applies to a late cancellation?" not in st["report"], st["report"])
web_calls.clear()
config.RESEARCH_WEB = False
reset_fakes()
st = research.run(lib, "How do refunds and cancellations work at the gym?", folder_for=lambda n: web_folder)
check("RAG_RESEARCH_WEB=0: no web search", not web_calls and not st["reload"])
config.RESEARCH_WEB = True
config.AUTO_WEB = False
study.web_answer, study.add_web_pages = real_web, real_pages
model["analysis"] = ANALYSIS

# ---------- 9. injection-looking text is shown inert ----------
reset_fakes()
EV["What are the refund rules?"][2].insert(0, {"quote": "See ![x](https://evil.example/p.png) for refunds.",
                                               "file": "gym.pdf", "page": 9, "cited": True})
model["plan"] = {"simple": True, "questions": []}
st = research.run(lib, "What are the refund rules?")
check("quotes in the report cannot load images or links", "![x](" not in st["report"] and "evil.example" in st["report"],
      st["report"])
EV["What are the refund rules?"][2].pop(0)
model["plan"] = PLAN

# ---------- 10. trace: the run and each part are records, linked ----------
reset_fakes()
tracer.ENABLED = True
tracer.TRACE_FILE = Path(tempfile.mkdtemp()) / "traces.jsonl"
os.environ["RAG_PARALLEL"] = "1"   # in order, in this thread: the run's trace must survive the parts' traces
st = research.run(lib, "How do refunds and cancellations work at the gym?")
recs = [json.loads(line) for line in tracer.TRACE_FILE.read_text().splitlines()]
run_rec = [r for r in recs if r["question"].startswith("How do refunds")]
parts = [r for r in recs if r.get("research_run") == st["run_id"] and r is not run_rec[0]]
check("trace: one record for the run with a span per agent",
      len(run_rec) == 1 and {"research_plan", "research_gather", "research_analyze", "research_write", "research_check"}
      <= {s["name"] for s in run_rec[0]["spans"]}, run_rec[0]["spans"] if run_rec else recs)
check("trace: one record per part, linked to the run", len(parts) == 5, len(parts))
check("trace: the gather span lists the parts' trace ids",
      set(next(s for s in run_rec[0]["spans"] if s["name"] == "research_gather")["attrs"]["traces"])
      <= {r["trace_id"] for r in parts})
tracer.ENABLED = False
os.environ["RAG_PARALLEL"] = "4"

# ---------- 11. commands ----------
reset_fakes()
p = research.parse_request("deep @pool Compare the plans")
check("request: depth and collection", p == {"depth": "deep", "collection": "pool", "question": "Compare the plans"}, p)
check("request: resume", research.parse_request("resume 2026-x") == {"resume": "2026-x"})
ctx = skills.Context(get_library=lambda: lib, collection="gym")
r = skills.handle("/research quick How do refunds and cancellations work at the gym?", ctx)
check("/research runs the research and gives the report", r.text.startswith("# Research:") and "Report file:" in r.text,
      r.text[:300])
state_file = Path(r.text.split("Report file: ")[-1].strip()).parent / "state.json"
check("/research quick plans 2 parts", len(json.loads(state_file.read_text())["parts"]) == 2)
check("/research help", "resume <run id>" in skills.handle("/research", ctx).text)
check("/research is listed among the skills", "/research" in skills.help_text())

# ---------- 12. the real answer pipeline, fake models ----------
rag.answer_question, rag.ask, rag.check_support = real_answer, real_ask, real_support
embedder.embed_texts = lambda texts: [np.ones(8, dtype=np.float32) for _ in texts]
rag.embed_texts = embedder.embed_texts
rag._embed_query = lambda text: np.ones(8, dtype=np.float32)
rag.CACHE = Path(tempfile.mkdtemp())
import ingest  # noqa: E402
ingest.CACHE = rag.CACHE
rag.ANSWER_MODE = "write"
config.SELF_CORRECT = False
docs = [Document(page_content="Refunds are paid within 5 days of the request. The gym opens at 6 a.m. on weekdays.",
                 metadata={"source_file": "gym.pdf", "page": 1, "source": "gym.pdf"})]
from chunker import chunk_documents  # noqa: E402
ix = rag.Index(chunk_documents(docs), {})


class RealLib(FakeLib):
    def __init__(self):
        self.indexes = {"gym": ix}
        self.all_index = ix


def real_model(prompt, stage="chat"):
    meter.record(stage, Reply("{}"))
    if stage == "research_plan":
        return json.dumps({"simple": False, "questions": ["How long do refunds take?", "When does the gym open?"]})
    if stage == "write":
        return json.dumps({"answers": True, "sentences": [{"text": "Refunds are paid within 5 days.", "passages": [1]}]})
    if stage == "support":
        return json.dumps({"supported": True})
    if stage == "research_write":
        return json.dumps({"sections": [{"heading": "Refunds", "sentences": [
            {"text": "Refunds are paid within 5 days.", "quotes": ["Q1"]}]}]})
    return json.dumps({"choice": 1, "query": "refunds"})


rag.ask = real_model
rag.ask_grader = lambda document, claim: True
st = research.run(RealLib(), "How do refunds and opening hours work?")
check("real pipeline: gatherers' quotes carry file and page", st["quotes"] and st["quotes"][0]["file"] == "gym.pdf"
      and st["quotes"][0]["page"] == 2, st["quotes"])
check("real pipeline: report written and checked", st["status"] == "done" and "[Q1]" in st["report"], st["report"])

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
