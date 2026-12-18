"""Traces (#9): one record per question, step by step, in logs/traces.jsonl.

A trace answers "why did the system give this answer?" without running it again. Each step
is a "span", the unit standard tracing tools use (OpenTelemetry, and LLM tools built on it):
a name, a start time, a duration, and attributes (what went in and came out). Keeping that
shape means the same records could later be sent to such a tool without a redesign.

    trace = tracer.start(question, collection=...)   # library.answer does this
    with tracer.span("retrieve", query=q) as s:       # rag.py marks its steps like this
        ...
        s["hits"] = 6                                 # attributes can be added inside
    tracer.finish(result)                             # writes one JSON line, returns the trace id

Nothing is sent anywhere: the file stays on this computer. RAG_TRACE=0 turns writing off
(the test scripts do this, so test runs do not fill the log). If the log cannot be written,
a warning is printed and the answer is still returned.
"""
import json
import os
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path

import meter

ROOT = Path(__file__).resolve().parents[1]
TRACE_FILE = Path(os.environ.get("RAG_TRACE_FILE", ROOT / "logs" / "traces.jsonl"))
ENABLED = os.environ.get("RAG_TRACE", "1") != "0"
SOURCE = "python"   # who asked: answer.py sets "cli", server.py "chat", mcp_server.py "mcp"

_write_lock = threading.Lock()
_local = threading.local()   # one trace per thread: the chat server answers requests in threads


def _get() -> dict | None:
    return getattr(_local, "trace", None)


def _set(tr: dict | None) -> None:
    _local.trace = tr


def preset(**attrs) -> None:
    """Fields for the NEXT trace started in this thread, for work done before it starts
    (the chat server rewrites a follow-up question before the library answers it)."""
    _local.pending = {**getattr(_local, "pending", {}), **attrs}


def discard_preset() -> None:
    """Drop fields set by preset() when no trace follows (a cached answer, say)."""
    _local.pending = {}


def _now_ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def start(question: str, **attrs) -> dict:
    """Begin a trace for one question. Replaces any trace left unfinished in this thread."""
    pending, _local.pending = getattr(_local, "pending", {}), {}
    tr = {"trace_id": uuid.uuid4().hex[:16], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
          "source": SOURCE, "question": question, **attrs, **pending, "spans": [], "_t0": time.perf_counter()}
    _set(tr)
    return tr


def current() -> dict | None:
    return _get()


@contextmanager
def separate():
    """Inside this block, start()/finish() make a trace of their own; the trace that was open
    before (if any) is open again after. Research runs (src/research.py) trace each sub-question
    as its own record, linked to the run, while the run itself is one more record."""
    saved = _get()
    try:
        yield
    finally:
        _set(saved)


def annotate(**attrs) -> None:
    """Add top-level fields to the current trace (no-op when there is none)."""
    if _get() is not None:
        _get().update(attrs)


@contextmanager
def span(name: str, **attrs):
    """Time one step. Yields the span's attribute dict so the caller can add results.
    An exception inside is recorded on the span (and re-raised)."""
    tr = _get()
    if tr is None:
        yield {}
        return
    calls_before = len(meter._calls)
    tr["_seq"] = tr.get("_seq", 0) + 1
    s = {"name": name, "seq": tr["_seq"], "depth": tr.get("_depth", 0),
         "start_ms": _now_ms(tr["_t0"]), "attrs": dict(attrs)}
    tr["_depth"] = s["depth"] + 1
    t = time.perf_counter()
    try:
        yield s["attrs"]
    except Exception as exc:
        s["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        tr["_depth"] = s["depth"]
        s["ms"] = _now_ms(t)
        new_calls = meter._calls[calls_before:]
        if new_calls:   # chat-model tokens used inside this step
            s["tokens"] = {"input": sum(c["input"] or 0 for c in new_calls),
                           "output": sum(c["output"] or 0 for c in new_calls)}
        tr["spans"].append(s)


def _summary(result: dict) -> dict:
    ev = (result.get("evidence") or [{}])[0] if result.get("status") == "answered" else {}
    out = {"status": result.get("status"),
           "answer": (result.get("answer") or "")[:500] or None,
           "answer_file": ev.get("file"), "answer_page": ev.get("page"),
           "clarifying_question": result.get("clarifying_question"),
           "rewrites": result.get("rewrites", 0),
           "tokens": result.get("tokens"),
           "collection": result.get("collection")}
    route = result.get("route") or {}
    if route:
        scores = list((route.get("scores") or {}).items())
        out["route"] = {"how": route.get("how"), "scores": dict(scores[:3]),
                        "lead": round(scores[0][1] - scores[1][1], 4) if len(scores) > 1 else None}
    # What the picker saw: the shortlist of each attempt, the choice, and why units were dropped.
    out["attempts"] = [{"query": a.get("query"), "picked": a.get("picked"), "top_chunks": a.get("top_chunks"),
                        "units_scored": a.get("units_scored"), "units_passed": a.get("units_passed"),
                        "shortlist": a.get("top_units", [])[:6]}
                       for a in result.get("trace") or []]
    return out


def finish(result: dict | None = None, error: BaseException | None = None) -> str | None:
    """Close the current trace, write it, and return its id (None when there is no trace)."""
    tr = _get()
    _set(None)
    if tr is None:
        return None
    t0 = tr.pop("_t0")
    tr.pop("_seq", None)
    tr.pop("_depth", None)
    tr["spans"].sort(key=lambda sp: sp["seq"])   # written when they end; listed in start order
    tr["total_ms"] = _now_ms(t0)
    if result is not None:
        tr.update(_summary(result))
    if error is not None:
        tr["status"] = "error"
        tr["error"] = f"{type(error).__name__}: {error}"
        failed = [s["name"] for s in tr["spans"] if s.get("error")]
        tr["failed_step"] = failed[0] if failed else None
        tr["error_where"] = traceback.format_exception(type(error), error, error.__traceback__)[-2].strip()[:300]
    if ENABLED:
        try:
            TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with _write_lock, TRACE_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(tr, ensure_ascii=False, default=str) + "\n")
        except OSError as err:
            print(f"[trace] could not write {TRACE_FILE}: {err}", file=sys.stderr)
    return tr["trace_id"]


def read_all(path: Path | None = None) -> list[dict]:
    """Every trace in the file, oldest first. Unreadable lines are skipped."""
    p = Path(path or TRACE_FILE)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
