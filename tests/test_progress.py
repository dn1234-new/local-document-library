"""Offline checks of progress lines (src/progress.py) and of saving embeddings part-way
(ingest.chunk_vectors), so a stopped first start keeps its work.   python tests/test_progress.py
"""
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("RAG_TRACE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import embedder  # noqa: E402
import ingest  # noqa: E402
from progress import Progress  # noqa: E402

failures = 0


def check(name, ok):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


out = io.StringIO()
p = Progress("Embedding", 3954, "chunks", every=0, out=out)
p.update(640)
p.update(3954)
lines = out.getvalue().splitlines()
check("progress line has count, percent and time left",
      lines and "640 of 3,954 chunks (16%), about" in lines[0] and "left" in lines[0])
check("a done line follows", len(lines) == 2 and "all 3,954 chunks done" in lines[1])
quiet = io.StringIO()
q = Progress("Embedding", 10, "chunks", every=60, out=quiet)
q.update(5)
q.update(10)
check("a short step prints nothing", quiet.getvalue() == "")


class Chunk:
    def __init__(self, text):
        self.page_content, self.metadata = text, {}


calls = {"n": 0, "stop_after": None}


def fake_embed(texts, batch_size=32):
    calls["n"] += 1
    if calls["stop_after"] is not None and calls["n"] > calls["stop_after"]:
        raise KeyboardInterrupt("stopped")
    return np.ones((len(texts), 4), dtype=np.float32)


embedder.embed_texts = fake_embed
ingest.CACHE = Path(tempfile.mkdtemp())
ingest.SAVE_EVERY = 0
ingest.EMBED_BATCH = 10
chunks = [Chunk(f"chunk {i}") for i in range(100)]

calls.update(n=0, stop_after=4)
try:
    ingest.chunk_vectors(chunks)
    check("the first run was stopped part-way", False)
except KeyboardInterrupt:
    check("the first run was stopped part-way", True)
saved = list(ingest.CACHE.glob("*.npz"))
check("work done before the stop was saved", len(saved) == 1 and len(np.load(saved[0])["keys"]) == 40)
check("no temporary file is left", not list(ingest.CACHE.glob("*.tmp")))
calls.update(n=0, stop_after=None)
vecs = ingest.chunk_vectors(chunks)
check("the next run embeds only the rest", calls["n"] == 6 and vecs.shape == (100, 4))
calls.update(n=0)
ingest.chunk_vectors(chunks)
check("a third run embeds nothing", calls["n"] == 0)

print(f"\n{failures} failed")
sys.exit(1 if failures else 0)
