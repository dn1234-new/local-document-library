"""Offline check: a sentence cut at a chunk edge is completed from the next chunk.
No Ollama: a fake embedder.   python tests/test_join.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("RAG_TRACE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import embedder  # noqa: E402
import rag  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

embedder.embed_texts = lambda texts: [np.ones(8, dtype=np.float32) for _ in texts]
rag.embed_texts = embedder.embed_texts
rag.CACHE = Path(tempfile.mkdtemp())

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def doc(text, i, file="a.pdf"):
    return Document(page_content=text, metadata={"chunk_id": f"{file}:c{i}", "source_file": file, "page": 1})


chunks = [
    doc("Members book classes online.\nThe plan requires that the member knows the class time in", 0),
    doc("knows the class time in advance. Refunds take five days.", 1),
    doc("Second file starts here without a cut.", 0, "b.pdf"),
    doc("A table follows", 2, "c.pdf"),
]
ix = rag.Index(chunks, {}, vectors=np.ones((len(chunks), 8), dtype=np.float32))
texts = [u["text"] for u in ix.all_units if u["chunk"] == 0]
joined = [u for u in ix.all_units if u.get("source_text")]
check("cut sentence completed from the next chunk",
      "The plan requires that the member knows the class time in advance." in texts, texts)
check("overlapping words are not repeated", not any("in knows the" in t for t in texts), texts)
check("only the cut sentence is joined", len(joined) == 1, [u["text"] for u in joined])
check("joined quote is still word for word",
      all(rag.norm(u["text"]) in rag.norm(u["source_text"]) for u in joined))
check("no joining across files", not any(u["chunk"] == 2 and u.get("source_text") for u in ix.all_units))

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
