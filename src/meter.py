"""Token meter: counts the tokens the chat model reads and writes, per question and per step.

Ollama reports two numbers with every reply (prompt_eval_count and eval_count); the
langchain_ollama client exposes them as usage_metadata. Local models cost no money per
token, but tokens decide speed, and they decide cost on any hosted model later.

Notes:
  - Only chat calls are counted. Embeddings are local and cached, so they are not.
  - The input count is what Ollama says it processed. Ollama may reuse a cached prompt
    prefix and then report fewer tokens than the full prompt. Treat it as "tokens the model
    worked on", good for comparing runs, not as an exact bill.
  - If a client does not report counts, the snapshot says so (reported: false).
"""
import threading

# One list of calls per thread: the chat server answers requests in threads, and src/workers.py runs
# independent model calls side by side; each worker's calls are handed back to the thread that asked
# (workers.map_llm), so a question's count stays whole. `meter._calls` is the current thread's list.
_local = threading.local()


def _list() -> list[dict]:
    if not hasattr(_local, "calls"):
        _local.calls = []
    return _local.calls


def __getattr__(name: str):
    if name == "_calls":
        return _list()
    raise AttributeError(name)


def reset() -> None:
    _list().clear()


def record(stage: str, message, model: str | None = None) -> None:
    """Remember one chat call. `message` is the reply object returned by the client."""
    usage = getattr(message, "usage_metadata", None) or {}
    meta = getattr(message, "response_metadata", None) or {}
    tokens_in = usage.get("input_tokens", meta.get("prompt_eval_count"))
    tokens_out = usage.get("output_tokens", meta.get("eval_count"))
    _list().append({"stage": stage, "input": tokens_in, "output": tokens_out, "model": model})


def snapshot() -> dict:
    """Totals since the last reset(), overall and per stage."""
    by_stage: dict[str, dict] = {}
    calls = _list()
    reported = all(c["input"] is not None and c["output"] is not None for c in calls)
    for c in calls:
        s = by_stage.setdefault(c["stage"], {"calls": 0, "input": 0, "output": 0})
        s["calls"] += 1
        s["input"] += c["input"] or 0
        s["output"] += c["output"] or 0
    tin = sum(s["input"] for s in by_stage.values())
    tout = sum(s["output"] for s in by_stage.values())
    return {"calls": len(calls), "reported": reported, "input": tin, "output": tout,
            "total": tin + tout, "by_stage": by_stage}
