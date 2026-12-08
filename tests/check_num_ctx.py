"""Real check (needs Ollama) that the smaller context windows (config.EMBED_NUM_CTX,
CHAT_NUM_CTX) cut nothing off.   python tests/check_num_ctx.py [collections]

1. Embeddings: the longest chunks of every collection are embedded again with the new window
   and compared with their cached vectors (made with Ollama's earlier 32768 window). A cut-off
   chunk would get a different vector; pass = every cosine similarity is at least 0.999.
2. Chat: the largest prompt any traced answer sent (logs/traces.jsonl, tokens per step) must fit
   in CHAT_NUM_CTX with room to spare for the reply (pass = under 75% of the window).
3. `ollama ps` is printed, to see the new sizes.
"""
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

import tracer  # noqa: E402
from config import CHAT_NUM_CTX, EMBED_MODEL, EMBED_NUM_CTX, prefixes_for  # noqa: E402
from embedder import embed_texts  # noqa: E402
from library import open_library  # noqa: E402

LONGEST = 40
ok = True
lib = open_library(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "collections"))
pairs = [(c.page_content, ix.vectors[i]) for ix in lib.indexes.values() for i, c in enumerate(ix.chunks)]
pairs.sort(key=lambda p: -len(p[0]))
pairs = pairs[:LONGEST]
prefix = prefixes_for(EMBED_MODEL)["document"]
fresh = np.asarray(embed_texts([prefix + t for t, _ in pairs]), dtype=np.float32)
fresh /= np.linalg.norm(fresh, axis=1, keepdims=True)
cos = [float(f @ (v / np.linalg.norm(v))) for f, (_, v) in zip(fresh, pairs)]
worst = int(np.argmin(cos))
print(f"1. Embeddings at num_ctx {EMBED_NUM_CTX}: {LONGEST} longest chunks ({len(pairs[0][0])} to "
      f"{len(pairs[-1][0])} characters), cosine with cached vectors: min {min(cos):.5f}, "
      f"median {float(np.median(cos)):.5f}")
if min(cos) < 0.999:
    ok = False
    print(f"   FAIL: a chunk's vector changed; it may be cut off. Longest-changed chunk starts: "
          f"{pairs[worst][0][:120]!r}")
else:
    print("   PASS")

traces = tracer.read_all()
biggest = max(((s.get("tokens") or {}).get("input", 0), s["name"]) for t in traces for s in t.get("spans", []))\
    if traces else (0, "-")
print(f"2. Chat at num_ctx {CHAT_NUM_CTX}: largest traced prompt {biggest[0]} tokens (step {biggest[1]}), "
      f"from {len(traces)} traces")
if not traces:
    print("   (no traces yet: run some questions with tracing on, then check again)")
elif biggest[0] > 0.75 * CHAT_NUM_CTX:
    ok = False
    print("   FAIL: prompts come close to the window; raise RAG_CHAT_NUM_CTX")
else:
    print("   PASS")

print("3. ollama ps:")
try:
    print(subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=20).stdout)
except Exception as exc:   # noqa: BLE001
    print(f"   could not run ollama ps: {exc}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
