"""Run independent work side by side, sized to the hardware that does it (roadmap: parallel workers).

Only work that is independent and runs on hardware with room to spare is split up:
  - CPU work (reading PDF tables, OCR of scanned pages) runs on a pool of CPU workers, one per
    performance core (or per core where the system does not tell them apart).
  - Independent model calls (the support check of each sentence of an answer, the questions of a
    study guide's question bank) run on as many threads as Ollama serves at once for one model:
    OLLAMA_NUM_PARALLEL, which is 1 by default for the llama.cpp runner, so by default nothing
    changes until Ollama is set to serve more. More threads than that would only queue in Ollama.
  - Steps that depend on each other (search, then write, then check) stay in order, and
    embeddings already go to the GPU in batches.

RAG_PARALLEL=1 turns all of it off (everything runs one at a time, as before). RAG_PARALLEL=<n>
fixes both pools at n. The default "auto" sizes them from src/models.probe() and Ollama's setting.

Model calls made in a worker thread are counted in the token meter of the thread that asked
(meter keeps one list per thread), so a question's count stays whole. Trace spans opened inside a
worker are not recorded (the trace belongs to the asking thread); the step around them is.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import meter  # noqa: E402
import threading  # noqa: E402

_inside = threading.local()   # set in a worker: a pool inside a worker runs its items in order


def _setting() -> int | None:
    """None = auto; a number = fixed size for both pools (1 = off)."""
    v = os.environ.get("RAG_PARALLEL", "auto").strip().lower()
    if v in ("", "auto"):
        return None
    try:
        return max(1, int(v))
    except ValueError:
        return None


def cpu_workers() -> int:
    fixed = _setting()
    if fixed:
        return fixed
    import models
    m = models.probe()
    return max(1, m["performance_cores"] or m["cpu_cores"])


def model_slots() -> int:
    fixed = _setting()
    if fixed:
        return fixed
    import models
    return max(1, models.plan()["ollama_parallel"])


def _with_meter(fn, item):
    """Run fn(item) in a worker thread with an empty meter list; hand back its calls."""
    meter.reset()
    _inside.yes = True
    try:
        result = fn(item)
    finally:
        _inside.yes = False
    return result, list(meter._calls)


def map_llm(fn, items: list, slots: int | None = None) -> list:
    """[fn(x) for x in items], with up to model_slots() calls at once; results in input order.
    The workers' token counts are added to the calling thread's meter, in input order."""
    items = list(items)
    n = 1 if getattr(_inside, "yes", False) else min(len(items), slots or model_slots())
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=n, thread_name_prefix="llm") as pool:
        done = list(pool.map(lambda x: _with_meter(fn, x), items))
    out = []
    for result, calls in done:
        meter._calls.extend(calls)
        out.append(result)
    return out


def map_cpu(fn, items: list, workers: int | None = None) -> list:
    """[fn(x) for x in items] on separate processes (fn must be a module-level function and items
    picklable); results in input order. One worker or one item: runs here, no processes."""
    items = list(items)
    n = min(len(items), workers or cpu_workers())
    if n <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=n) as pool:
        return list(pool.map(fn, items))


def map_threads(fn, items: list, workers: int | None = None) -> list:
    """Like map_cpu, but on threads: for work that waits on another program (OCR runs the
    tesseract program, so threads are enough and nothing has to be pickled)."""
    items = list(items)
    n = min(len(items), workers or cpu_workers())
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=n, thread_name_prefix="cpu") as pool:
        return list(pool.map(fn, items))


def split(n: int, parts: int) -> list[tuple[int, int]]:
    """n items cut into at most `parts` contiguous ranges [start, end) of nearly equal size."""
    parts = max(1, min(parts, n))
    size, extra = divmod(n, parts)
    out, start = [], 0
    for i in range(parts):
        end = start + size + (1 if i < extra else 0)
        if end > start:
            out.append((start, end))
        start = end
    return out
