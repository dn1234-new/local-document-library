"""Offline check of the parallel worker pools (src/workers.py) and where they are used.
No Ollama: fake models.   python tests/test_workers.py
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("RAG_TRACE", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import meter  # noqa: E402
import workers  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


class Reply:
    def __init__(self, n):
        self.usage_metadata = {"input_tokens": n, "output_tokens": 1}


# 1. Model-call pool: order, real overlap, token meter handed back
def slow(x):
    time.sleep(0.2)
    meter.record("test", Reply(x))
    return x * 10


meter.reset()
t = time.perf_counter()
out = workers.map_llm(slow, [1, 2, 3, 4], slots=4)
took = time.perf_counter() - t
check("results come back in input order", out == [10, 20, 30, 40], out)
check("four calls with four slots overlap (about 0.2 s, not 0.8 s)", took < 0.6, f"{took:.2f} s")
check("the workers' token counts land in the caller's meter, in order",
      [c["input"] for c in meter._calls] == [1, 2, 3, 4], meter._calls)

meter.reset()
t = time.perf_counter()
workers.map_llm(slow, [1, 2, 3], slots=1)
check("one slot = one at a time, in this thread", time.perf_counter() - t >= 0.6 and len(meter._calls) == 3)

names = []


def outer(x):
    return workers.map_llm(lambda y: names.append(threading.current_thread().name) or y, [x, x + 1], slots=4)


out = workers.map_llm(outer, [1, 3], slots=2)
check("a pool inside a worker runs in order in that worker (no pools of pools)",
      out == [[1, 2], [3, 4]] and all(n.startswith("llm") for n in names), (out, names))

meter.reset()
seen = []
threading.Thread(target=lambda: (meter.record("other", Reply(9)), seen.append(len(meter._calls)))).start()
time.sleep(0.1)
check("another thread's calls do not reach this thread's meter", seen == [1] and meter._calls == [], meter._calls)

# 2. Settings
os.environ["RAG_PARALLEL"] = "1"
check("RAG_PARALLEL=1: both pools are one at a time", workers.cpu_workers() == 1 and workers.model_slots() == 1)
os.environ["RAG_PARALLEL"] = "3"
check("RAG_PARALLEL=3 fixes both pools at 3", workers.cpu_workers() == 3 and workers.model_slots() == 3)
os.environ["RAG_PARALLEL"] = "auto"
import models  # noqa: E402
check("auto: CPU pool = performance cores (or all cores)",
      workers.cpu_workers() == (models.probe()["performance_cores"] or models.probe()["cpu_cores"]))

# 3. CPU pool
check("map_cpu runs in other processes and keeps the order", workers.map_cpu(abs, [-3, 2, -1], workers=3) == [3, 2, 1])
check("split cuts 10 into near-equal ranges", workers.split(10, 3) == [(0, 4), (4, 7), (7, 10)], workers.split(10, 3))
check("split never makes empty ranges", workers.split(2, 5) == [(0, 1), (1, 2)], workers.split(2, 5))

# 4. Tables of a real PDF: the same rows read in parallel as in order
try:
    import tables
    from pypdf import PdfReader
    pdf = ROOT / "tests" / "public" / "p501.pdf"
    texts = {i: p.extract_text() or "" for i, p in enumerate(PdfReader(str(pdf)).pages)}
    os.environ["RAG_PARALLEL"] = "1"
    one = tables.read_tables(pdf, texts)
    os.environ["RAG_PARALLEL"] = "4"
    many = tables.read_tables(pdf, texts)
    check("tables read in parallel = tables read in order (IRS p501)", one == many and len(one) > 0, (len(one), len(many)))
except ImportError as exc:
    print(f"SKIP  tables ({exc})")
finally:
    os.environ["RAG_PARALLEL"] = "auto"

# 5. Support checks of one answer run side by side and give the same result
import embedder  # noqa: E402
import rag  # noqa: E402

embedder.embed_texts = lambda texts: [np.ones(8, dtype=np.float32) for _ in texts]
rag.embed_texts = embedder.embed_texts
rag.CACHE = Path(tempfile.mkdtemp())
S = [{"text": "Refunds are paid within five days."}, {"text": "The gym opens at 6 a.m."},
     {"text": "Members may cancel two hours before."}]
WRITE = {"answers": True, "sentences": [{"text": "Refunds are paid within five days.", "passages": [1]},
                                        {"text": "The gym opens at 6 a.m.", "passages": [2]},
                                        {"text": "Members get free towels.", "passages": [3]}]}
rag.ask = lambda prompt, stage="chat": json.dumps(WRITE)


def grader(document, claim):
    time.sleep(0.2)
    meter.record("support_grader", Reply(5))
    return "towels" not in claim


rag.ask_grader = grader
os.environ["RAG_PARALLEL"] = "1"
meter.reset()
seq = rag.write_answer("q", S)
os.environ["RAG_PARALLEL"] = "3"
meter.reset()
t = time.perf_counter()
par = rag.write_answer("q", S)
took = time.perf_counter() - t
check("parallel support checks give the same answer", seq == par and len(par["kept"]) == 2
      and par["dropped"][0]["text"] == "Members get free towels.", (seq, par))
check("three checks overlap (about 0.2 s, not 0.6 s)", took < 0.5, f"{took:.2f} s")
check("all three checks are counted", sum(c["stage"] == "support_grader" for c in meter._calls) == 3, meter._calls)
os.environ["RAG_PARALLEL"] = "auto"

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
