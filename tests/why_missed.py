"""Why did the right sentence not reach the model? Read-only diagnosis, uses Ollama embeddings.

For each question, it repeats the first search the system makes and reports, for every
sentence (unit) that contains the expected keyword:
  - whether its chunk was found by meaning (retrieve) or only searched as a neighbour,
  - its place in the final ranking (the model sees the top PICK_FROM that pass the rules),
  - its place by meaning (dense) and by keywords (BM25), with both scores,
  - any rule that rejected it.
It also prints the sentences that ranked above it, so you can see what pushed it out.

Usage (from the project root):
    python tests/why_missed.py <folder> <question file> [part of a question ...]
With no question parts, every question with an expected keyword is checked.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import PICK_FROM  # noqa: E402
from library import open_library  # noqa: E402
from rag import context_chunks, score_units  # noqa: E402
from scoring import norm  # noqa: E402

folder, qfile, *parts = sys.argv[1:]
questions = [q for q in json.loads(Path(qfile).read_text()) if q.get("expected_keyword")]
if parts:
    questions = [q for q in questions if any(p.lower() in q["question"].lower() for p in parts)]
library = open_library(folder)


def index_for(q):
    files = set(q.get("expected_source") or [])
    for ix in library.indexes.values():
        if not files or any(c.metadata.get("source_file") in files for c in ix.chunks):
            return ix
    return next(iter(library.indexes.values()))


def short(t, n=110):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + "..."


for q in questions:
    ix = index_for(q)
    kws = [norm(k) for k in (q["expected_keyword"] if isinstance(q["expected_keyword"], list) else [q["expected_keyword"]])]
    hits = ix.retrieve(q["question"])
    chunk_ids = context_chunks(ix, hits)
    units = score_units(ix, q["question"], chunk_ids)
    passed = [u for u in units if not u["rejected"]]
    dense = sorted(range(len(units)), key=lambda i: -units[i]["score"])
    bm25 = sorted(range(len(units)), key=lambda i: -units[i]["keyword_score"])
    print(f"\n## {q['question']}   keyword: {q['expected_keyword']}")
    print(f"   searched {len(units)} sentences in {len(chunk_ids)} chunks; {len(passed)} pass the rules; the model sees the top {PICK_FROM}")
    found = False
    for i, u in enumerate(units):
        if not any(k in norm(u["text"]) for k in kws):
            continue
        found = True
        where = ("found by meaning" if u["chunk"] in hits else
                 "neighbour of a found chunk" if u["chunk"] in chunk_ids else "keyword search only")
        rank = passed.index(u) + 1 if u in passed else None
        print(f"   - {short(u['text'])}")
        print(f"     chunk {ix.ids[u['chunk']]} ({where}); place among passing: {rank}; "
              f"by meaning {dense.index(i) + 1} (score {u['score']}); by keywords {bm25.index(i) + 1} "
              f"(BM25 {u['keyword_score']}); rejected: {u['rejected'] or 'no'}")
    if not found:
        print("   - no sentence with the keyword was searched at all (its chunk was not found)")
    print("   top of the list the model sees:")
    for r, u in enumerate(passed[:PICK_FROM], 1):
        print(f"     {r}. [{u['score']}, BM25 {u['keyword_score']}] {short(u['text'])}")
