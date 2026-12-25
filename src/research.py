"""Multi-agent research (roadmap): a question too big for one answer becomes a short report.

    /research <question>                    in the tutor, the chat server (Open WebUI) and skills.py
    /research deep @physics <question>      depth quick / standard / deep; @collection limits the scope
    /research resume <run id>               finish a run that stopped
    python src/research.py "<question>" [--depth deep] [--collection physics] [--dir collections]

What "agents" means here: each agent is the local chat model given one job and its own prompt.
A plain Python coordinator (this file, no agent framework) decides who works when:

  1. Planner: splits the question into 2, 4 or 6 sub-questions (quick / standard / deep). A question
     that asks for one fact is not split: it is answered the normal way.
  2. Gatherers: one per sub-question, one after another (side by side with
     RAG_RESEARCH_PARALLEL_PARTS=1; see config.py for why that is off). Each runs the normal answer pipeline (search, self-check) and hands back
     only document quotes with file and page, never its own prose.
  3. Analyst: reads all quotes and lists where they agree, where they disagree, and what the
     question asks that no quote answers. Each gap becomes one more search (at most 2), and a gap
     still open can be searched on the web (config.AUTO_WEB): the pages found are added to the
     collection as one change that `/library undo` reverses.
  4. Writer: writes the report from the quotes only, citing quote ids (Q1, Q2...) after each sentence.
  5. Checker: every sentence must cite quotes that state it (a number must appear in them; then the
     support check of src/rag.py, with the separate grader model). Sentences that fail are left out.

The shared state is a "blackboard": research/<run id>/state.json, written after every step, so a
run that stopped is finished with `/research resume <run id>` without redoing the steps already
done. The report is research/<run id>/report.md. Limits (config.RESEARCH_MAX_CALLS and
RESEARCH_MAX_SECONDS) skip the optional steps (analyst, gap search, web) once reached; the writer
and checker always run. The run is one trace in logs/traces.jsonl with a span per agent; each
gatherer's answer is a trace of its own that names the run (research_run).

Prompt injection: gatherers only pass on quotes that already passed rag.score_units (passages that
speak to an AI are left out), every prompt that shows quotes carries rag.DATA_RULE, and the report
shows quotes and model text with links and images made inert (rag.inert_markdown).

Delegation over A2A (step B, --agents or agents=[...]): the gatherers' searches go to other library
agents (src/a2a_agent.py on another server, or the same server acting for another user) as A2A
tasks, all agents at once for each part (src/a2a_remote.py). Each agent searches only the documents
it may see and sends back its status and quotes as data; the coordinator merges them (the same
quote twice is kept once) and the analyst, writer and checker run here as before. An agent that
fails or times out is listed in the report, and the run goes on. Web search for gaps is off in
this mode (there is no collection here to add pages to). The agents' own model tokens are counted
separately ("in the agents"). On one machine all agents share the same model, so this is slower
than the in-process run; it exists to learn delegation, not for speed.

Limits of the idea, said plainly: every agent is the same chat model, so the gain can only come
from the structure (more searches, a plan, a check of every sentence), at several times the tokens
and time of one answer. tests/check_research.py measures it against the single answer.
"""
import argparse
import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import meter  # noqa: E402
import rag  # noqa: E402
import tracer  # noqa: E402
import workers  # noqa: E402
from library import ALL  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "research"
DEPTHS = {"quick": 2, "standard": 4, "deep": 6}
QUOTES_PER_ANSWER = 3        # quotes a gatherer hands back from one answer
WRITER_QUOTES = 16           # quotes the writer sees (about 2,500 tokens at QUOTE_CHARS)
QUOTE_CHARS = 600
MAX_GAPS = 2                 # extra searches for the analyst's gaps
WEB_GAPS = 2                 # gaps searched on the web at most
REPORT_SENTENCES = 14
REPORT_SECTIONS = 4

PLAN_PROMPT = """Research question: {question}
{about}
Split the research question into at most {n} short, separate questions that can each be answered
by searching the documents. Together they must cover everything the research question asks. Each
must stand on its own: repeat the subject instead of writing "it" or "they". Do not add topics the
research question does not ask about.
If the research question asks for one single fact, it needs no splitting: reply with
"simple": true and an empty list.
Reply with JSON only: {{"simple": <true or false>, "questions": ["<question>", ...]}}"""

ANALYZE_PROMPT = """Research question: {question}

Quotes copied from the documents, each with its id:
{quotes}

""" + rag.DATA_RULE + """
Compare the quotes. List the points on which quotes agree, the points on which quotes disagree or
give different values, and the parts of the research question that no quote answers.
For each such gap, write one short search question that could find it in the documents.
Reply with JSON only: {{"agree": [{{"point": "<point>", "quotes": ["Q1", ...]}}],
"conflict": [{{"point": "<point>", "quotes": ["Q2", ...]}}], "gaps": ["<search question>", ...]}}"""

WRITE_PROMPT = """Research question: {question}

Quotes copied from the documents, each with its id:
{quotes}
{notes}
""" + rag.DATA_RULE + """
Write a short report that answers the research question using only these quotes. Use at most
{sections} sections with short headings and at most {n} sentences in all, in plain words. Each
sentence states facts from the quotes and lists the ids of the quotes it comes from. Do not add
anything the quotes do not say. Where quotes disagree, say so.
Reply with JSON only: {{"sections": [{{"heading": "<heading>",
"sentences": [{{"text": "<sentence>", "quotes": ["Q1", ...]}}]}}]}}"""

_CITE = re.compile(r"\s*[\[(]\s*(?:Q\s*\d+\s*(?:[,;]\s*|and\s+)?)+[\])]", re.I)


# ---------- blackboard ----------

def new_state(question: str, depth: str, scope: str) -> dict:
    return {"run_id": time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6], "question": question,
            "depth": depth, "scope": scope, "status": "running", "steps": {}, "quotes": [],
            "skipped": [], "web_pages": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def state_path(run_id: str) -> Path:
    if not re.fullmatch(r"[\w-]+", run_id or ""):
        raise ValueError(f"not a research run id: {run_id!r}")
    return run_dir() / run_id / "state.json"


def save(state: dict) -> None:
    p = state_path(state["run_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(p)


def load(run_id: str) -> dict:
    p = state_path(run_id)
    if not p.exists():
        raise FileNotFoundError(f"no research run {run_id} (looked in {p.parent})")
    return json.loads(p.read_text(encoding="utf-8"))


_run_place = threading.local()   # multi-user mode: this thread's runs live in the asking user's folder


def run_dir() -> Path:
    return getattr(_run_place, "dir", None) or RUN_DIR


def runs(folder: Path | None = None) -> list[str]:
    return sorted((p.parent.name for p in (folder or run_dir()).glob("*/state.json")), reverse=True)


# ---------- helpers ----------

def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def _ids(raw, known: set[str]) -> list[str]:
    """Quote ids from a model reply ("Q3", 3, "3", or a list of them), only ids that exist."""
    if not isinstance(raw, list):
        raw = [raw]
    out = []
    for x in raw:
        m = re.fullmatch(r"\s*Q?\s*(\d+)\s*", str(x), re.I)
        q = f"Q{m.group(1)}" if m else None
        if q in known and q not in out:
            out.append(q)
    return out


def _over(state: dict, t0: float, calls0: int) -> str | None:
    """Why the optional steps must be skipped now, or None."""
    if len(meter._calls) - calls0 >= config.RESEARCH_MAX_CALLS:
        return f"model call limit ({config.RESEARCH_MAX_CALLS})"
    if time.time() - t0 >= config.RESEARCH_MAX_SECONDS:
        return f"time limit ({config.RESEARCH_MAX_SECONDS} s)"
    return None


def _quotes_of(result: dict) -> list[dict]:
    """What a gatherer hands back from one answer: quotes with their source, no prose."""
    if "agent_quotes" in result:   # gathered by agents over A2A: already chosen by each agent
        return result["agent_quotes"]
    ev = result.get("evidence") or []
    if result.get("status") == "answered":
        cited = [e for e in ev if e.get("cited")] or ev[:1]
        return cited[:QUOTES_PER_ANSWER]
    if result.get("status") == "clarify":   # the documents answer per case: every case is a fact
        return ev[:QUOTES_PER_ANSWER]
    return []


def _add_quotes(state: dict, question: str, found: list[dict]) -> list[str]:
    """Put quotes on the blackboard (the same quote found twice is kept once). Returns their ids."""
    by_text = {_norm(q["quote"]): q for q in state["quotes"]}
    ids = []
    for e in found:
        text = str(e.get("quote") or "").strip()
        if not text:
            continue
        q = by_text.get(_norm(text))
        if q is None:
            q = {"id": f"Q{len(state['quotes']) + 1}", "quote": text, "file": e.get("file"), "page": e.get("page"), "where": e.get("where"),
                 **({"url": e["url"], "fetched": e.get("fetched")} if e.get("url") else {}), "for": []}
            state["quotes"].append(q)
            by_text[_norm(text)] = q
        if question not in q["for"]:
            q["for"].append(question)
        ids.append(q["id"])
    return ids


def _where(q: dict) -> str:
    if q.get("url"):
        return f"web page {q['url']}" + (f", fetched {q['fetched']}" if q.get("fetched") else "")
    if q.get("where"):
        return f"{q.get('file')}, {q['where']}"
    return f"{q.get('file')}" + (f", page {q['page']}" if q.get("page") else "")


def _quote_lines(quotes: list[dict]) -> str:
    return "\n\n".join(f"[{q['id']}] {q['quote'][:QUOTE_CHARS]}" for q in quotes)


# ---------- the agents ----------

def plan(question: str, about: str, n: int) -> dict:
    """Planner: {"simple": bool, "questions": [...]} with at most n distinct sub-questions."""
    about_line = f"The documents: {about}\n" if about else ""
    with tracer.span("research_plan", depth=n) as sp:
        reply = rag.ask(PLAN_PROMPT.format(question=question, about=about_line, n=n), stage="research_plan")
        sp["reply"] = reply[:200]
    got = rag.parse(reply)
    got = got if isinstance(got, dict) else {}
    qs, seen = [], set()
    for q in got.get("questions") or []:
        q = str(q).strip() if isinstance(q, (str, int, float)) else ""
        if len(q) >= 8 and _norm(q) not in seen:
            seen.add(_norm(q))
            qs.append(q)
    qs = qs[:n]
    simple = rag._is_true(got.get("simple")) or len(qs) < 2
    return {"simple": simple, "questions": [] if simple else qs, "reply": reply[:500]}


def gather(answer_fn, question: str, run_id: str) -> dict:
    """Gatherer: answer one sub-question with the normal pipeline; keep its quotes.
    Its trace is a record of its own (research_run names the run); its model calls are added to
    the calling thread's token meter, which the answer pipeline would otherwise reset."""
    saved = list(meter._calls)
    t = time.time()
    out = {"question": question}
    with tracer.separate():
        tracer.start(question, research_run=run_id)
        try:
            r = answer_fn(question)
            out.update(status=r.get("status"), answer=r.get("answer"),
                       clarifying_question=r.get("clarifying_question"), quotes=_quotes_of(r),
                       trace_id=tracer.finish(r))
            if "agents" in r:
                out["agents"] = r["agents"]
        except Exception as exc:   # noqa: BLE001  (one failed part must not end the run)
            tracer.finish(error=exc)
            out.update(status="error", error=f"{type(exc).__name__}: {exc}", quotes=[])
        finally:
            calls = list(meter._calls)   # the pipeline resets the meter; put the earlier calls back
            if calls[:len(saved)] != saved:
                meter._calls[:] = saved + calls
    out["calls"] = len(meter._calls) - len(saved)
    out["seconds"] = round(time.time() - t, 1)
    return out


def analyze(question: str, quotes: list[dict]) -> dict:
    """Analyst: agreements, conflicts (each with valid quote ids) and gap questions."""
    known = {q["id"] for q in quotes}
    with tracer.span("research_analyze", quotes=len(quotes)) as sp:
        reply = rag.ask(ANALYZE_PROMPT.format(question=question, quotes=_quote_lines(quotes)),
                        stage="research_analyze")
        sp["reply"] = reply[:200]
    got = rag.parse(reply)
    got = got if isinstance(got, dict) else {}

    def points(key):
        out = []
        for p in got.get(key) or []:
            if isinstance(p, dict) and str(p.get("point", "")).strip():
                ids = _ids(p.get("quotes"), known)
                if ids:
                    out.append({"point": str(p["point"]).strip(), "quotes": ids})
        return out
    gaps = [str(g).strip() for g in got.get("gaps") or [] if isinstance(g, str) and len(g.strip()) >= 8]
    return {"agree": points("agree"), "conflict": points("conflict"), "gaps": gaps}


def writer_quotes(state: dict) -> list[dict]:
    """The quotes the writer sees: taken in turn from each sub-question, so every part is represented."""
    groups = {}
    for q in state["quotes"]:
        groups.setdefault(q["for"][0] if q["for"] else "", []).append(q)
    picked, lists = [], list(groups.values())
    while len(picked) < WRITER_QUOTES and any(lists):
        for lst in lists:
            if lst and len(picked) < WRITER_QUOTES:
                picked.append(lst.pop(0))
    return sorted(picked, key=lambda q: int(q["id"][1:]))


def write(question: str, quotes: list[dict], conflicts: list[dict]) -> list[dict]:
    """Writer: [{"heading", "sentences": [{"text", "quotes": [ids]}]}] citing only quotes it was shown."""
    known = {q["id"] for q in quotes}
    notes = ""
    if conflicts:
        notes = "\nPoints where the quotes disagree:\n" + "\n".join(
            f"- {c['point']} ({', '.join(c['quotes'])})" for c in conflicts) + "\n"
    with tracer.span("research_write", quotes=len(quotes)) as sp:
        reply = rag.ask(WRITE_PROMPT.format(question=question, quotes=_quote_lines(quotes), notes=notes,
                                            sections=REPORT_SECTIONS, n=REPORT_SENTENCES), stage="research_write")
        sp["reply"] = reply[:200]
    got = rag.parse(reply)
    sections, count = [], 0
    for s in (got.get("sections") if isinstance(got, dict) else None) or []:
        if not isinstance(s, dict):
            continue
        sents = []
        for item in s.get("sentences") or []:
            if not isinstance(item, dict) or count >= REPORT_SENTENCES:
                continue
            text = _CITE.sub("", str(item.get("text", ""))).strip()
            if text:
                sents.append({"text": text, "quotes": _ids(item.get("quotes"), known)})
                count += 1
        if sents:
            sections.append({"heading": str(s.get("heading") or "").strip()[:100], "sentences": sents})
    return sections


def check(sections: list[dict], quotes: list[dict]) -> dict:
    """Checker: each sentence is kept only if the quotes it cites state it. Returns
    {"sections": [...kept...], "dropped": [{"text", "quotes", "why"}]}."""
    by_id = {q["id"]: q for q in quotes}
    todo, dropped = [], []
    for si, s in enumerate(sections):
        for item in s["sentences"]:
            cited = [by_id[i]["quote"] for i in item["quotes"]]
            if not cited:
                dropped.append({**item, "why": "cites no quote"})
            elif not rag.numbers_supported(item["text"], cited):
                dropped.append({**item, "why": "a number is not in the cited quotes"})
            else:
                todo.append((si, item))
    with tracer.span("research_check", sentences=len(todo)) as sp:
        verdicts = workers.map_llm(lambda x: rag.check_support(
            x[1]["text"], [(int(i[1:]), by_id[i]["quote"]) for i in x[1]["quotes"]]), todo)
        sp["supported"] = sum(1 for v in verdicts if v)
    keep = {id(item) for (_, item), ok in zip(todo, verdicts) if ok}
    dropped += [{**item, "why": "the cited quotes do not state it"} for (_, item), ok in zip(todo, verdicts) if not ok]
    kept = []
    for s in sections:
        sents = [i for i in s["sentences"] if id(i) in keep]
        if sents:
            kept.append({"heading": s["heading"], "sentences": sents})
    return {"sections": kept, "dropped": dropped}


# ---------- report ----------

def render(state: dict) -> str:
    safe = rag.inert_markdown
    q = state["question"]
    lines = [f"# Research: {safe(q)}", ""]
    steps = state["steps"]
    used: list[str] = []
    if state.get("mode") == "single":
        g = (steps.get("gather") or [{}])[0]
        lines.append("This question asks for one thing, so it was answered directly, without a research plan.")
        lines.append("")
        if g.get("status") == "answered":
            lines.append(safe(g.get("answer") or ""))
            used = _add_ids(state, g)
        elif g.get("status") == "clarify":
            lines.append("The documents answer this differently depending on a detail. "
                         + safe(g.get("clarifying_question") or ""))
            used = _add_ids(state, g)
        else:
            lines.append("Not found: the documents do not answer this.")
    else:
        checked = steps.get("check") or {}
        sections = checked.get("sections") or []
        if sections:
            lines.append("_Written by the model from the document quotes listed below. Each sentence was "
                         "checked against the quotes it cites; check important points in the quotes._")
            for s in sections:
                lines += ["", f"## {safe(s['heading'] or 'Findings')}", ""]
                for item in s["sentences"]:
                    lines.append(f"{safe(item['text'])} [{', '.join(item['quotes'])}]")
                    used += [i for i in item["quotes"] if i not in used]
        elif state["quotes"]:
            lines.append("No report sentence could be checked against the quotes, so only the quotes "
                         "found are listed below.")
            used = [x["id"] for x in state["quotes"]]
        else:
            lines.append("Not found: the documents do not answer this.")
        conflicts = [c for c in (steps.get("analyze") or {}).get("conflict", [])]
        if conflicts and sections:
            lines += ["", "## Where the documents differ (the analyst's reading)", ""]
            for c in conflicts:
                lines.append(f"- {safe(c['point'])} [{', '.join(c['quotes'])}]")
                used += [i for i in c["quotes"] if i not in used]
        missing = [g["question"] for g in _all_gathered(state) if not g.get("quotes")]
        if missing and (sections or state["quotes"]):
            lines += ["", "## Not found in the documents", ""] + [f"- {safe(m)}" for m in missing]
        if checked.get("dropped"):
            lines += ["", f"_{len(checked['dropped'])} sentence(s) of the draft were left out: the quotes they "
                      "cite do not state them._"]
    by_id = {x["id"]: x for x in state["quotes"]}
    if used:
        lines += ["", "## Quotes (the documents' own words)", ""]
        for i in sorted(used, key=lambda s: int(s[1:])):
            x = by_id[i]
            web = " (a web page, not your documents; added to the collection)" if x.get("url") else ""
            lines.append(f"- **{i}** ({safe(_where(x))}){web}: \"{safe(x['quote'][:QUOTE_CHARS])}\"")
    if state.get("web_pages"):
        lines += ["", f"Web pages added to {state['scope']} for gaps: {', '.join(state['web_pages'])}. "
                  f"`/library undo {state['scope']}` removes them."]
    if state.get("skipped"):
        lines += ["", "Skipped to stay within the limits: " + "; ".join(state["skipped"]) + "."]
    failed = [(g["question"], a) for g in _all_gathered(state) for a in g.get("agents") or [] if a.get("error")]
    if failed:
        lines += ["", "## Agents that did not answer", ""] + [
            f"- {safe(a['agent'])} on \"{safe(q[:80])}\": {safe(a['error'][:200])}" for q, a in failed]
    t = state.get("tokens") or {}
    by = f" (searches by {len(state['agents'])} agents over A2A: {state.get('agent_tokens', 0)} more tokens in the agents)" \
        if state.get("agents") else ""
    lines += ["", f"Run {state['run_id']}: {len(state.get('parts') or [])} part(s), "
              f"{t.get('calls', '?')} model calls, {t.get('total', '?')} tokens{by}, {state.get('seconds', '?')} s. "
              f"Saved in research/{state['run_id']}/."]
    return "\n".join(lines)


def _add_ids(state: dict, g: dict) -> list[str]:
    keys = {_norm(e.get("quote", "")) for e in g.get("quotes") or []}
    return [x["id"] for x in state["quotes"] if _norm(x["quote"]) in keys]


def _all_gathered(state: dict) -> list[dict]:
    return (state["steps"].get("gather") or []) + (state["steps"].get("gather_gaps") or [])


# ---------- coordinator ----------

def _map_parts(fn, parts: list) -> list:
    """Gatherers side by side (config.RESEARCH_PARALLEL_PARTS) or one after another."""
    if config.RESEARCH_PARALLEL_PARTS:
        return workers.map_llm(fn, parts)
    return [fn(p) for p in parts]


_read_only = threading.local()


class read_only:
    """No web pages added to anyone's documents by research run in this thread (requests from other
    agents over A2A only read: src/a2a_agent.py)."""

    def __enter__(self):
        self.before = getattr(_read_only, "on", False)
        _read_only.on = True

    def __exit__(self, *exc):
        _read_only.on = self.before


class _AgentsLibrary:
    """Stands in for a library.Library when the documents are behind A2A agents: no local index."""
    indexes: dict = {}
    all_index = None

    def route(self, question, collection=None):
        return {"question": question, "collection": ALL}

    def about(self, name):
        return ""


def agent_answer(agents, question: str) -> dict:
    """One part asked of every agent at once (src/a2a_remote.py), merged like one answer: answered
    when any agent answered; each agent's quotes kept (at most QUOTES_PER_ANSWER from each)."""
    import a2a_remote
    got = a2a_remote.ask_all(agents, question)
    quotes, seen = [], set()
    for g in got:
        for q in (g.get("quotes") or [])[:QUOTES_PER_ANSWER]:
            if _norm(q["quote"]) not in seen:
                seen.add(_norm(q["quote"]))
                quotes.append({**q, "agent": g["agent"]})
    statuses = [g.get("status") for g in got]
    status = next((s for s in ("answered", "clarify") if s in statuses), "unsure" if quotes or "unsure" in statuses else "error")
    answers = [g["answer"] for g in got if g.get("status") == "answered" and g.get("answer")]
    return {"status": status, "answer": answers[0] if answers else None, "agent_quotes": quotes,
            "agents": [{k: g.get(k) for k in ("agent", "status", "seconds", "tokens", "error") if g.get(k) is not None}
                       for g in got]}


def run(lib, question: str, depth: str | None = None, collection: str | None = None,
        folder_for=None, progress=None, run_id: str | None = None, folder: Path | None = None,
        agents=None) -> dict:
    """Research a question over a library.Library. Returns the state, with "report" (Markdown),
    "path" (the report file) and "reload" (True when web pages were added to a collection).
    folder_for(name) -> the collection's folder, used only to add web pages for gaps.
    folder: where runs are kept (default RUN_DIR; multi-user mode gives each user their own).
    agents: a list of a2a_remote.Agent: the parts are searched by those agents over A2A instead
    (lib may then be None)."""
    _run_place.dir = folder
    try:
        return _run(lib if lib is not None else _AgentsLibrary(), question, depth, collection, folder_for,
                    progress, run_id, agents)
    finally:
        _run_place.dir = None


def _run(lib, question, depth, collection, folder_for, progress, run_id, agents=None) -> dict:
    say = progress or (lambda s: None)
    if run_id:
        state = load(run_id)
        question, depth = state["question"], state["depth"]
        say(f"Resuming research run {run_id}.")
    else:
        depth = (depth or config.RESEARCH_DEPTH).lower()
        depth = depth if depth in DEPTHS else "standard"
        r = lib.route(question, collection=collection)
        question = r["question"]
        state = new_state(question, depth, r["collection"])
    scope = state["scope"]
    if agents:
        state["agents"] = [a.name for a in agents]

        def answer_fn(q):
            return agent_answer(agents, q)
    else:
        index = lib.all_index if scope == ALL or scope not in lib.indexes else lib.indexes[scope]

        def answer_fn(q):
            result = rag.answer_question(index, q)
            result["collection"] = scope
            return result

    def gather_one(q):
        g = gather(answer_fn, q, state["run_id"])
        by = "".join(f"; {a['agent']}: {a.get('status')}" + (f" ({a['error'][:80]})" if a.get("error") else "")
                     for a in g.get("agents") or [])
        say(f"  {g['status']} in {g['seconds']} s, {len(g.get('quotes') or [])} quote(s): {q[:70]}{by}")
        return g

    t0, calls0 = time.time(), 0
    meter.reset()
    tracer.start(question, research_run=state["run_id"], depth=depth, collection=scope)
    steps = state["steps"]
    try:
        if "plan" not in steps:
            names = list(lib.indexes) if scope == ALL else [scope]
            about = "; ".join(f"{n}: {lib.about(n)}" for n in names if n in lib.indexes)
            say(f"Planning ({depth}: up to {DEPTHS[depth]} parts)...")
            steps["plan"] = plan(question, about, DEPTHS[depth])
            save(state)
        p = steps["plan"]
        state["mode"] = "single" if p["simple"] else "research"
        state["parts"] = [question] if p["simple"] else p["questions"]
        if p["simple"]:
            say("One fact is asked: answering it directly.")
        else:
            say("Parts:\n" + "\n".join(f"  {i + 1}. {q}" for i, q in enumerate(p["questions"])))

        if "gather" not in steps:
            at_once = min(len(state['parts']), workers.model_slots()) if config.RESEARCH_PARALLEL_PARTS else 1
            say(f"Searching the documents for {len(state['parts'])} part(s), {at_once} at a time...")
            with tracer.span("research_gather", parts=len(state["parts"])) as sp:
                steps["gather"] = _map_parts(gather_one, state["parts"])
                sp["traces"] = [g.get("trace_id") for g in steps["gather"]]
            for g in steps["gather"]:
                _add_quotes(state, g["question"], g.get("quotes") or [])
            save(state)
        say(f"Found {len(state['quotes'])} quote(s).")

        if state["mode"] == "research":
            if "analyze" not in steps:
                why = _over(state, t0, calls0)
                if why:
                    state["skipped"].append(f"analyst ({why})")
                    steps["analyze"] = {"agree": [], "conflict": [], "gaps": []}
                elif len(state["quotes"]) >= 2:
                    say("Comparing the quotes (agreements, conflicts, gaps)...")
                    steps["analyze"] = analyze(question, state["quotes"])
                else:
                    steps["analyze"] = {"agree": [], "conflict": [], "gaps": []}
                save(state)
            if "gather_gaps" not in steps:
                asked = {_norm(q) for q in state["parts"]}
                gaps = [g for g in steps["analyze"]["gaps"] if _norm(g) not in asked][:MAX_GAPS]
                why = _over(state, t0, calls0)
                if gaps and why:
                    state["skipped"].append(f"gap search ({why})")
                    gaps = []
                if gaps:
                    say(f"Searching for {len(gaps)} gap(s)...")
                with tracer.span("research_gaps", gaps=len(gaps)):
                    steps["gather_gaps"] = _map_parts(gather_one, gaps)
                for g in steps["gather_gaps"]:
                    _add_quotes(state, g["question"], g.get("quotes") or [])
                save(state)
            if "web" not in steps:
                steps["web"] = {"searched": [], "off": True} if agents else _web_gaps(state, lib, folder_for, t0, calls0, say)
                save(state)
            if "write" not in steps:
                if state["quotes"]:
                    say("Writing the report from the quotes...")
                    steps["write"] = write(question, writer_quotes(state), steps["analyze"]["conflict"])
                else:
                    steps["write"] = []
                save(state)
            if "check" not in steps:
                if steps["write"]:
                    say("Checking every sentence against its quotes...")
                steps["check"] = check(steps["write"], state["quotes"])
                save(state)
        if state["mode"] == "single":
            g = steps["gather"][0]
            found = g.get("status") in ("answered", "clarify")
        else:
            found = bool((steps.get("check") or {}).get("sections"))
        state["status"] = "done" if found else ("quotes_only" if state["quotes"] else "not_found")
    except Exception as exc:
        tracer.finish(error=exc)
        state["status"] = "stopped"
        state["error"] = f"{type(exc).__name__}: {exc}"
        save(state)
        raise
    state["tokens"] = meter.snapshot()
    if agents:
        state["agent_tokens"] = sum(int(a.get("tokens") or 0) for g in _all_gathered(state) for a in g.get("agents") or [])
    state["seconds"] = round(time.time() - t0, 1) + float(state.get("seconds_before") or 0)
    state["seconds_before"] = state["seconds"]
    state["report"] = render(state)
    state["trace_id"] = tracer.finish({"status": state["status"], "answer": state["report"],
                                       "tokens": state["tokens"], "collection": scope})
    save(state)
    path = state_path(state["run_id"]).parent / "report.md"
    path.write_text(state["report"] + "\n", encoding="utf-8")
    state["path"] = str(path)
    state["reload"] = bool(state.get("web_pages"))
    return state


def _web_gaps(state: dict, lib, folder_for, t0: float, calls0: int, say) -> dict:
    """Parts still without quotes are searched on the web (config.AUTO_WEB and RESEARCH_WEB); the
    pages that answer are added to the collection, all of them one change for `/library undo`."""
    open_parts = [g["question"] for g in _all_gathered(state) if not g.get("quotes")][:WEB_GAPS]
    scope = state["scope"]
    folder = folder_for(scope) if folder_for and scope != ALL else None
    if not open_parts:
        return {"searched": []}
    if not (config.AUTO_WEB and config.RESEARCH_WEB) or getattr(_read_only, "on", False):
        return {"searched": [], "off": True}
    if folder is None:
        state["skipped"].append("web search for gaps (no single collection to add pages to)")
        return {"searched": []}
    why = _over(state, t0, calls0)
    if why:
        state["skipped"].append(f"web search ({why})")
        return {"searched": []}
    import sources
    import study
    say(f"Searching the web for {len(open_parts)} part(s) the documents do not answer...")
    out = []
    with tracer.span("research_web", parts=len(open_parts)), \
            sources.recording(folder, "research", state["question"][:120]):   # one undo for the run
        for q in open_parts:
            try:
                w = study.web_answer(q, lib.about(scope) if scope in lib.indexes else "")
                item = {"asked": q, "verified": False, "web": w}
                study.add_web_pages(item, folder, by="research")
            except Exception as exc:   # noqa: BLE001  (network, robots.txt, browser)
                out.append({"question": q, "error": f"{type(exc).__name__}: {exc}"})
                continue
            state["web_pages"] += item.get("web_pages") or []
            wq = item.get("web_quote")
            if wq:
                ids = _add_quotes(state, q, [{"quote": wq["quote"], "file": wq.get("file"), "url": wq["url"],
                                              "fetched": wq.get("fetched")}])
                for g in _all_gathered(state):
                    if g["question"] == q:
                        g["quotes"] = [{"quote": wq["quote"], "url": wq["url"]}]
            else:
                ids = []
            out.append({"question": q, "pages": item.get("web_pages") or [], "quotes": ids,
                        "error": w.get("error")})
    return {"searched": out}


# ---------- command line ----------

def parse_request(text: str) -> dict:
    """"deep @physics What ..." -> {"depth": "deep", "collection": "physics", "question": "What ..."}.
    "resume <id>" -> {"resume": id}."""
    words = text.strip().split(maxsplit=1)
    out = {"depth": None, "collection": None, "question": text.strip()}
    if words and words[0].lower() == "resume":
        return {"resume": words[1].strip() if len(words) > 1 else ""}
    if words and words[0].lower() in DEPTHS:
        out["depth"] = words[0].lower()
        out["question"] = words[1].strip() if len(words) > 1 else ""
    m = re.match(r"^@([\w-]+)\s+(.*)$", out["question"], re.S)
    if m:
        out["collection"], out["question"] = m.group(1), m.group(2).strip()
    return out


def main() -> None:
    import project
    from library import open_library
    ap = argparse.ArgumentParser(description="Multi-agent research over your documents.")
    ap.add_argument("question", nargs="?", default="")
    ap.add_argument("--depth", choices=list(DEPTHS))
    ap.add_argument("--collection")
    ap.add_argument("--resume", metavar="RUN_ID")
    ap.add_argument("--dir", default=None, help="the library folder (default: collections/ or RAG_DATA_DIR)")
    ap.add_argument("--list", action="store_true", help="list earlier runs")
    ap.add_argument("--agents", help="search through these A2A library agents instead, comma separated: "
                    "URL or URL#as=<email> (multi-user mode, local test)")
    a = ap.parse_args()
    if a.list:
        print("\n".join(runs()) or "No research runs yet.")
        return
    if not a.question and not a.resume:
        ap.error("give a question, or --resume RUN_ID")
    tracer.SOURCE = "cli"
    if a.agents:
        import a2a_remote
        state = run(None, a.question, depth=a.depth, progress=lambda s: print(s, file=sys.stderr, flush=True),
                    run_id=a.resume, agents=a2a_remote.parse_agents(a.agents))
        print(state["report"])
        print(f"\nReport: {state['path']}", file=sys.stderr)
        return
    root = a.dir or str(project.library_root())
    lib = open_library(root)

    def folder_for(name):
        try:
            return project.find(name, Path(root))
        except SystemExit:
            return None
    state = run(lib, a.question, depth=a.depth, collection=a.collection, folder_for=folder_for,
                progress=lambda s: print(s, file=sys.stderr, flush=True), run_id=a.resume)
    print(state["report"])
    print(f"\nReport: {state['path']}", file=sys.stderr)


if __name__ == "__main__":
    main()
