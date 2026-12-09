"""Read-only diagnosis of the trace log (#9): where time and tokens go, what fails, what is declined.

    python src/doctor.py                  # report on every trace in logs/traces.jsonl
    python src/doctor.py --days 7         # only the last 7 days
    python src/doctor.py --source chat    # only questions asked through the chat server (cli, chat, mcp)
    python src/doctor.py --json           # the same analysis as JSON (dashboard.py uses it)

It changes nothing. Every finding says what it is based on (how many traces, example trace ids
to open with trace_show.py) and which code runs that step, so a fix can be discussed and
approved first. The thresholds below are starting points written before any real traces were
seen; they are not tuned.
"""
import inspect
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracer  # noqa: E402

SLOW_STEP_SHARE = 0.5      # one step taking more than half of the answer time is the bottleneck
ERROR_RATE = 0.02          # more than 2% of questions failing is worth a look
DECLINE_RATE = 0.25        # a collection declining more than a quarter of its questions
REWRITE_RATE = 0.30        # rewrites cost an extra chat call and a second search
SEARCH_ALL_RATE = 0.30     # routing unclear for many questions: descriptions may overlap
REPEAT_EMBED = 2           # the same question embedded this many times or more per answer
MIN_TRACES = 5             # fewer than this: no rates are reported, only a list

# Which code runs each step (module, qualified name). Line numbers are looked up at run time.
STEP_CODE = {
    "route": ("library", "Library.route"),
    "build_all_index": ("library", "Library.all_index"),
    "embed_query": ("rag", "embed_query"),
    "retrieve": ("rag", "Index.retrieve"),
    "score_units": ("rag", "score_units"),
    "pick": ("rag", "_answer_question"),
    "clarify_check": ("picker", "needs_clarification"),
    "rewrite": ("rag", "_answer_question"),
    "condense": ("condense", "condense"),
    "grade_relevance": ("selfcheck", "grade_relevance"),
    "grade_useful": ("selfcheck", "grade_useful"),
    "regenerate": ("selfcheck", "write_checked"),
    "research_plan": ("research", "plan"),
    "research_gather": ("research", "gather"),
    "research_analyze": ("research", "analyze"),
    "research_gaps": ("research", "run"),
    "research_web": ("research", "_web_gaps"),
    "research_write": ("research", "write"),
    "research_check": ("research", "check"),
}


def where(step: str) -> str:
    """'src/rag.py:253 score_units' for a step, or just the name if the code cannot be loaded."""
    mod_name, qual = STEP_CODE.get(step, (None, None))
    if not mod_name:
        return "?"
    try:
        mod = __import__(mod_name)
        obj = mod
        for part in qual.split("."):
            obj = getattr(obj, part)
        obj = getattr(obj, "fget", obj)   # a property
        line = inspect.getsourcelines(obj)[1]
        return f"src/{mod_name}.py:{line} {qual}"
    except Exception:   # noqa: BLE001  (Ollama libraries missing, renamed function...)
        return f"src/{mod_name}.py {qual}"


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def self_times(spans: list[dict]) -> list[float]:
    """Each span's own time: its duration minus the steps nested directly inside it."""
    own = [s.get("ms", 0.0) for s in spans]
    stack: list[int] = []
    for i, s in enumerate(spans):
        d = s.get("depth", 0)
        while stack and spans[stack[-1]].get("depth", 0) >= d:
            stack.pop()
        if stack:
            own[stack[-1]] -= s.get("ms", 0.0)
        stack.append(i)
    return [max(0.0, x) for x in own]


def load(days: float | None = None, source: str | None = None, path=None) -> list[dict]:
    traces = tracer.read_all(path)
    if days:
        cutoff = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - days * 86400))
        traces = [t for t in traces if t.get("time", "")[:19] >= cutoff]
    if source:
        traces = [t for t in traces if t.get("source") == source]
    return traces


def analyse(traces: list[dict]) -> dict:
    n = len(traces)
    out: dict = {"traces": n, "findings": []}
    if not n:
        return out
    out["from"], out["to"] = traces[0].get("time", "")[:19], traces[-1].get("time", "")[:19]
    out["by_source"] = dict(Counter(t.get("source") for t in traces))
    out["by_status"] = dict(Counter(t.get("status") for t in traces))
    totals = [t.get("total_ms", 0) for t in traces]
    out["answer_ms"] = {"median": round(statistics.median(totals)), "p95": round(pct(totals, 95)),
                        "max": round(max(totals))}

    # ---- steps: own time, share of the answer, critical path ----
    own_by_step: dict[str, list[float]] = defaultdict(list)
    critical = Counter()
    critical_examples: dict[str, list[str]] = defaultdict(list)
    embeds_per_trace = []
    for t in traces:
        spans = t.get("spans", [])
        own = self_times(spans)
        per: dict[str, float] = defaultdict(float)
        for s, o in zip(spans, own):
            per[s["name"]] += o
        for name, ms in per.items():
            own_by_step[name].append(ms)
        if per:
            top = max(per, key=per.get)
            critical[top] += 1
            if len(critical_examples[top]) < 3:
                critical_examples[top].append(t["trace_id"][:8])
        embeds_per_trace.append(sum(1 for s in spans if s["name"] == "embed_query"))
    all_ms = sum(totals) or 1
    steps = []
    for name, vals in own_by_step.items():
        steps.append({"step": name, "count": len(vals), "median_ms": round(statistics.median(vals), 1),
                      "p95_ms": round(pct(vals, 95), 1), "share_of_time": round(sum(vals) / all_ms, 3),
                      "critical_in": critical.get(name, 0), "code": where(name)})
    # The chat server's follow-up rewrite happens before the trace starts; it is stored as condense_ms.
    cond = [t["condense_ms"] for t in traces if t.get("condense_ms") is not None]
    if cond:
        steps.append({"step": "condense", "count": len(cond), "median_ms": round(statistics.median(cond), 1),
                      "p95_ms": round(pct(cond, 95), 1), "share_of_time": round(sum(cond) / all_ms, 3),
                      "critical_in": 0, "code": where("condense"),
                      "note": "before the search starts; not included in total_ms"})
    steps.sort(key=lambda s: -s["share_of_time"])
    out["steps"] = steps
    unaccounted = sum(totals) - sum(sum(v) for v in own_by_step.values())
    out["time_outside_steps_share"] = round(max(0.0, unaccounted) / all_ms, 3)

    # ---- tokens ----
    toks = [(t.get("tokens") or {}).get("total") or 0 for t in traces if t.get("status") != "error"]
    by_stage = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0})
    for t in traces:
        for k, v in ((t.get("tokens") or {}).get("by_stage") or {}).items():
            for f in ("calls", "input", "output"):
                by_stage[k][f] += v.get(f, 0)
    out["tokens"] = {"median": statistics.median(toks) if toks else 0, "p95": pct(toks, 95),
                     "by_stage": dict(by_stage)}

    # ---- collections ----
    coll: dict[str, Counter] = defaultdict(Counter)
    for t in traces:
        c = t.get("collection") or "?"
        coll[c]["questions"] += 1
        coll[c][t.get("status") or "?"] += 1
        coll[c]["rewrites"] += 1 if t.get("rewrites") else 0
    out["collections"] = {c: dict(v) for c, v in sorted(coll.items(), key=lambda kv: -kv[1]["questions"])}

    # ---- lists ----
    ok = [t for t in traces if t.get("status") != "error"]
    out["slowest"] = [{"id": t["trace_id"][:8], "ms": round(t.get("total_ms", 0)), "question": t.get("question", "")[:90]}
                      for t in sorted(ok, key=lambda t: -t.get("total_ms", 0))[:5]]
    out["declined"] = [{"id": t["trace_id"][:8], "collection": t.get("collection"), "question": t.get("question", "")[:90],
                        "why": ("model said none answers" if any(a.get("picked") == 0 for a in t.get("attempts") or [])
                                else "no sentence passed the rules" if all((a.get("units_passed") or 0) == 0 for a in t.get("attempts") or [{}])
                                else "other")}
                       for t in traces if t.get("status") == "unsure"][-15:]
    errors = Counter((t.get("failed_step") or "?", (t.get("error") or "")[:80]) for t in traces if t.get("status") == "error")
    out["errors"] = [{"step": s, "error": e, "count": c, "code": where(s)} for (s, e), c in errors.most_common(10)]

    # ---- findings ----
    F = out["findings"]

    def ex(pred, k=3):
        return [t["trace_id"][:8] for t in traces if pred(t)][:k]

    if n < MIN_TRACES:
        F.append({"level": "info", "title": f"Only {n} trace(s): rates below are not meaningful yet",
                  "evidence": f"{n} traces", "examples": [], "code": "", "idea": "Ask more questions, then run again."})
        return out
    for s in steps:
        if s["step"] in STEP_CODE and s["critical_in"] / n > SLOW_STEP_SHARE:
            F.append({"level": "bottleneck",
                      "title": f"'{s['step']}' is the slowest step in {s['critical_in']} of {n} answers "
                               f"(median {s['median_ms']} ms, {round(100 * s['share_of_time'])}% of all answer time)",
                      "evidence": f"own time per step across {n} traces", "examples": critical_examples[s["step"]],
                      "code": s["code"],
                      "idea": {"pick": "The chat model call. Shorter shortlist (PICK_FROM) or a smaller model would cut it; measure accuracy first.",
                               "score_units": "Sentence embedding and BM25. New sentences are embedded on first sight; repeated questions should get faster.",
                               "retrieve": "Vector search. Check the store is in use (config.STORE) and not the in-memory fallback.",
                               "embed_query": "Ollama embedding calls. See the repeated-embedding finding.",
                               "rewrite": "Rewrites add a chat call and a second search."}.get(s["step"], "")})
    med_embeds = statistics.median(embeds_per_trace) if embeds_per_trace else 0
    if med_embeds >= REPEAT_EMBED:
        e = next((s for s in steps if s["step"] == "embed_query"), None)
        # e["median_ms"] is the time of ALL embed calls in one answer; one call is that divided by the count
        saved = round((e["median_ms"] if e else 0) * (med_embeds - 1) / med_embeds)
        F.append({"level": "waste",
                  "title": f"The question is embedded {med_embeds:g} times per answer (median); "
                           f"about {saved} ms per answer could be saved by embedding it once",
                  "evidence": f"embed_query steps per trace, {n} traces", "examples": ex(lambda t: True),
                  "code": where("embed_query") + " (called from Library.scores, Index.retrieve, score_units)",
                  "idea": "Cache the last question's vector inside rag.embed_query."})
    errs = by_status_rate(traces, "error")
    if errs > ERROR_RATE:
        top = out["errors"][0] if out["errors"] else {}
        F.append({"level": "error", "title": f"{round(100 * errs)}% of questions failed; most often in '{top.get('step')}': {top.get('error')}",
                  "evidence": f"{out['by_status'].get('error', 0)} of {n} traces", "examples": ex(lambda t: t.get("status") == "error"),
                  "code": top.get("code", ""), "idea": "trace_show.py --errors lists them; check Ollama is running if the error is a connection error."})
    for c, v in out["collections"].items():
        if v["questions"] >= MIN_TRACES and v.get("unsure", 0) / v["questions"] > DECLINE_RATE:
            F.append({"level": "quality", "title": f"'{c}' declines {v.get('unsure', 0)} of {v['questions']} questions",
                      "evidence": f"status 'unsure' in collection {c}", "examples": ex(lambda t, c=c: t.get("collection") == c and t.get("status") == "unsure"),
                      "code": where("pick"),
                      "idea": "Read the declined list: either the documents lack the answer (a gap to fill) or the right sentence was not shortlisted."})
    rw = sum(1 for t in traces if t.get("rewrites")) / n
    if rw > REWRITE_RATE:
        F.append({"level": "cost", "title": f"{round(100 * rw)}% of questions needed a rewrite (an extra chat call and search)",
                  "evidence": f"rewrites > 0 in {n} traces", "examples": ex(lambda t: t.get("rewrites")), "code": where("rewrite"),
                  "idea": "Often the first search missed; look at what the rewrite changed in trace_show."})
    multi = [t for t in traces if (t.get("route") or {}).get("how") in ("score", "all")]
    if len(multi) >= MIN_TRACES:
        sa = sum(1 for t in multi if t["route"]["how"] == "all") / len(multi)
        out["search_all_rate"] = round(sa, 3)
        if sa > SEARCH_ALL_RATE:
            F.append({"level": "routing", "title": f"{round(100 * sa)}% of routed questions had no clear collection and searched all",
                      "evidence": f"route.how in {len(multi)} traces", "examples": ex(lambda t: (t.get("route") or {}).get("how") == "all"),
                      "code": where("route"), "idea": "Collections may overlap in topic; the search-all fallback costs one larger search, not accuracy."})
    if out["time_outside_steps_share"] > 0.2:
        F.append({"level": "info", "title": f"{round(100 * out['time_outside_steps_share'])}% of answer time is in no traced step",
                  "evidence": "total_ms minus the steps", "examples": [], "code": "src/rag.py _answer_question",
                  "idea": "Add a span around the untraced code to see where it goes."})
    return out


def by_status_rate(traces, status):
    return sum(1 for t in traces if t.get("status") == status) / max(1, len(traces))


def report(a: dict) -> str:
    if not a["traces"]:
        return f"No traces in {tracer.TRACE_FILE}. Ask some questions first (RAG_TRACE=0 turns tracing off)."
    L = [f"Traces: {a['traces']}  ({a['from']} to {a['to']})   by source: {a['by_source']}",
         f"Outcomes: {a['by_status']}",
         f"Answer time: median {a['answer_ms']['median']} ms, p95 {a['answer_ms']['p95']} ms, max {a['answer_ms']['max']} ms",
         f"Tokens per question: median {a['tokens']['median']}, p95 {a['tokens']['p95']}"]
    if a.get("search_all_rate") is not None:
        L.append(f"Searched all collections: {round(100 * a['search_all_rate'])}% of routed questions")
    L += ["", "FINDINGS" if a["findings"] else "FINDINGS: none above the thresholds"]
    for i, f in enumerate(a["findings"], 1):
        L += [f"{i}. [{f['level']}] {f['title']}",
              f"   based on: {f['evidence']}" + (f"; examples: {', '.join(f['examples'])}" if f["examples"] else ""),
              f"   code: {f['code']}" if f["code"] else "", f"   idea: {f['idea']}" if f["idea"] else ""]
        L = [x for x in L if x]
    L += ["", "TIME BY STEP (own time, nested steps subtracted; 'slowest in' = the critical path)",
          f"  {'step':16} {'count':>6} {'median':>9} {'p95':>9} {'share':>6} {'slowest in':>10}  code"]
    for s in a["steps"]:
        L.append(f"  {s['step']:16} {s['count']:>6} {s['median_ms']:>7} ms {s['p95_ms']:>7} ms "
                 f"{round(100 * s['share_of_time']):>5}% {s['critical_in']:>10}  {s['code']}"
                 + (f"   ({s['note']})" if s.get("note") else ""))
    L.append(f"  time in no step: {round(100 * a['time_outside_steps_share'])}%")
    L += ["", "BY COLLECTION"]
    for c, v in a["collections"].items():
        L.append(f"  {c:20} {v['questions']:>4} questions   answered {v.get('answered', 0)}  clarify {v.get('clarify', 0)}  "
                 f"declined {v.get('unsure', 0)}  error {v.get('error', 0)}  rewrites {v.get('rewrites', 0)}")
    if a["tokens"]["by_stage"]:
        L += ["", "TOKENS BY STAGE"]
        for k, v in a["tokens"]["by_stage"].items():
            L.append(f"  {k:10} {v['calls']:>5} calls   input {v['input']:>8}   output {v['output']:>6}")
    if a["errors"]:
        L += ["", "ERRORS"] + [f"  {e['count']:>3}x  in {e['step']}: {e['error']}   ({e['code']})" for e in a["errors"]]
    L += ["", "SLOWEST QUESTIONS (python src/trace_show.py <id>)"]
    L += [f"  {s['id']}  {s['ms']:>6} ms  {s['question']}" for s in a["slowest"]]
    if a["declined"]:
        L += ["", "DECLINED (gaps in the documents, or the right sentence was missed)"]
        L += [f"  {d['id']}  [{d['collection']}] {d['why']}: {d['question']}" for d in a["declined"]]
    return "\n".join(L)


def main(args: list[str]) -> None:
    days = float(args[args.index("--days") + 1]) if "--days" in args else None
    source = args[args.index("--source") + 1] if "--source" in args else None
    a = analyse(load(days, source))
    print(json.dumps(a, indent=1, ensure_ascii=False, default=str) if "--json" in args else report(a))


if __name__ == "__main__":
    main(sys.argv[1:])
