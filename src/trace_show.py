"""Read the trace log (logs/traces.jsonl, written by tracer.py).

    python src/trace_show.py              # the last question, step by step
    python src/trace_show.py 3            # the 3rd from last
    python src/trace_show.py 4f2a9c       # the trace whose id starts with 4f2a9c
    python src/trace_show.py --list 20    # the last 20 questions, one line each
    python src/trace_show.py --errors     # only the questions that failed with an error
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracer  # noqa: E402

BAR = 30   # characters for the longest step in the timeline


def one_line(t: dict) -> str:
    status = t.get("status") or "?"
    where = t.get("collection") or "-"
    tokens = (t.get("tokens") or {}).get("total")
    return (f"{t['trace_id'][:8]}  {t.get('time', '')[:19]}  {t.get('source', ''):5} {status:9} "
            f"{t.get('total_ms', 0) / 1000:5.1f}s  {tokens if tokens is not None else '-':>5} tok  "
            f"{where[:15]:15}  {t.get('question', '')[:60]}")


def timeline(spans: list[dict], total: float) -> list[str]:
    longest = max([s.get("ms", 0) for s in spans] + [1])
    out = []
    for s in spans:   # in start order; a step inside another (embed_query inside route) is indented
        depth = s.get("depth", 0)
        bar = "#" * max(1, round(BAR * s.get("ms", 0) / longest))
        extra = []
        if s.get("tokens"):
            extra.append(f"{s['tokens']['input']}+{s['tokens']['output']} tok")
        for k, v in (s.get("attrs") or {}).items():
            if k in ("chunks", "reply"):
                continue
            extra.append(f"{k}={v}")
        if s.get("error"):
            extra.append(f"ERROR {s['error']}")
        name = ("  " * depth + s["name"])[:18]
        out.append(f"  {s['start_ms']:8.0f} ms  {name:18} {s.get('ms', 0):8.1f} ms  {bar:<{BAR}}  "
                   + ", ".join(str(e) for e in extra)[:120])
    out.append(f"  total {total:.0f} ms")
    return out


def show(t: dict) -> None:
    print(f"Trace {t['trace_id']}   {t.get('time', '')}   asked from: {t.get('source')}")
    print(f"Question: {t.get('question')}")
    if t.get("condensed"):
        print(f"  (typed: {t.get('typed_question')!r}; rewritten from the conversation "
              f"in {t.get('condense_ms')} ms, {t.get('condense_tokens')} tokens)")
    if t.get("extra_context"):
        print(f"Detail from the user: {t['extra_context']}")
    r = t.get("route") or {}
    if r:
        scores = ", ".join(f"{n} {v}" for n, v in (r.get("scores") or {}).items())
        print(f"Route: {r.get('how')} -> {t.get('collection')}   (best-chunk scores: {scores}; lead {r.get('lead')})")
    print("\nSteps:")
    for line in timeline(t.get("spans", []), t.get("total_ms", 0)):
        print(line)
    for n, a in enumerate(t.get("attempts") or [], 1):
        print(f"\nAttempt {n}: search query {a.get('query')!r}")
        print(f"  closest chunks: {', '.join(a.get('top_chunks') or [])}")
        print(f"  sentences scored {a.get('units_scored')}, passed the rules {a.get('units_passed')}; "
              f"model picked {a.get('picked') if a.get('picked') is not None else '-'} (0 = none answers)")
        print("  ranked sentences (the model sees the ones with no rejection, in this order):")
        for i, u in enumerate(a.get("shortlist") or [], 1):
            why = "; ".join(u.get("rejected") or []) or "ok"
            print(f"   {i}. sim {u.get('score')}  bm25 {u.get('keyword_score')}  [{why}]  {u.get('text', '')[:110]}")
    print(f"\nOutcome: {t.get('status')}")
    if t.get("answer"):
        print(f"  answer ({t.get('answer_file')}, page {t.get('answer_page')}): {t['answer'][:300]}")
    if t.get("clarifying_question"):
        print(f"  asked: {t['clarifying_question']}")
    if t.get("error"):
        print(f"  error in step {t.get('failed_step')}: {t['error']}\n  at {t.get('error_where')}")
    tok = t.get("tokens") or {}
    if tok:
        by = ", ".join(f"{k} {v['input']}+{v['output']}" for k, v in (tok.get("by_stage") or {}).items())
        print(f"  tokens: {tok.get('total')} ({by or 'no chat calls'})")


def main(args: list[str]) -> None:
    traces = tracer.read_all()
    if not traces:
        sys.exit(f"No traces yet in {tracer.TRACE_FILE}. Ask a question first (RAG_TRACE=0 turns tracing off).")
    if args and args[0] in ("--list", "--errors"):
        pick = [t for t in traces if args[0] == "--list" or t.get("status") == "error"]
        n = int(args[1]) if len(args) > 1 else 20
        for t in pick[-n:]:
            print(one_line(t))
        return
    if not args:
        show(traces[-1])
    elif args[0].isdigit() and len(args[0]) < 4:
        k = int(args[0])
        if not 1 <= k <= len(traces):
            sys.exit(f"There are {len(traces)} traces.")
        show(traces[-k])
    else:
        hits = [t for t in traces if t["trace_id"].startswith(args[0])]
        if not hits:
            sys.exit(f"No trace id starts with {args[0]}.")
        show(hits[-1])


if __name__ == "__main__":
    main(sys.argv[1:])
