"""Checks for the vector store (#5): src/store.py, src/ingest.py and rag.open_collection.

Offline (no Ollama, no PDFs; a fake embedder and a temporary data folder):
    python tests/test_store.py

Real (your data folder and Ollama; leaves your index_store/ untouched, uses a temporary one):
    python tests/test_store.py --real data

The real check was the decision test for #5 and now guards the store. It reports:
  - whether the chunks (text and metadata, in order) are identical to the memory index;
  - for every question in the test sets, whether the top-5 chunks are the same, in the same order;
  - start-up time: first start (empty store), next start (nothing changed), memory index;
  - the size of the store on disk.
A backend passes when chunks and every top-5 match exactly.
"""
import json
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import ingest  # noqa: E402
import rag  # noqa: E402

BACKENDS = ["lancedb"]   # Chroma was tested on 2026-12-05 and dropped (see src/store.py)
failures = 0


def first_difference(a, b) -> str:
    """Where two chunk lists first differ, for the failure message."""
    if len(a) != len(b):
        return f"{len(a)} chunks vs {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        if x.page_content != y.page_content:
            return f"chunk {i}: text differs"
        if x.metadata != y.metadata:
            keys = sorted(k for k in set(x.metadata) | set(y.metadata) if x.metadata.get(k) != y.metadata.get(k))
            return f"chunk {i}: metadata {keys}: {[x.metadata.get(k) for k in keys]} vs {[y.metadata.get(k) for k in keys]}"
    return ""


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def use(store_kind: str, store_dir: Path) -> None:
    """Point every module at this store kind and folder."""
    for mod in (config, ingest, rag):
        if hasattr(mod, "STORE"):
            mod.STORE = store_kind
    ingest.STORE_DIR = store_dir


def fake_vec(text: str, dim: int = 64) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().split():
        v[zlib.crc32(w.encode()) % dim] += 1.0
    v[0] += 0.01
    return v


def offline() -> None:
    import embedder
    embedder.embed_texts = lambda texts: [fake_vec(t) for t in texts]
    rag.embed_query = fake_vec
    real_tmp = Path(tempfile.mkdtemp())
    tmp = real_tmp.parent / (real_tmp.name + "_link")   # reached through a link, as /var is on a Mac
    tmp.symlink_to(real_tmp)
    ingest.CACHE = tmp / "cache"
    data = tmp / "data"
    data.mkdir()
    words = "fee deadline spring fall plan renewal invoice refund support account price discount".split()
    rng = np.random.default_rng(1)
    for name in ("alpha.txt", "beta.md", "it's here.txt"):
        paras = [" ".join(rng.choice(words, 12)) + "." for _ in range(40)]
        (data / name).write_text("\n\n".join(paras), encoding="utf-8")
    queries = [" ".join(rng.choice(words, 3)) for _ in range(30)]

    use("memory", tmp / "store")
    mem = rag.open_collection(str(data))
    want = [mem.retrieve(q) for q in queries]

    for kind in BACKENDS:
        print(f"\n-- {kind}")
        use(kind, tmp / f"store_{kind}")
        idx = rag.open_collection(str(data))
        diff = first_difference(idx.chunks, mem.chunks)
        check("same chunks and order as memory", not diff, diff)
        got = [idx.retrieve(q) for q in queries]
        check("same top-5 as memory for 30 queries", got == want,
              f"{sum(a != b for a, b in zip(got, want))} differ")
        store = ingest.open_default_store()
        r = ingest.sync(store, str(data), quiet=True)
        check("second sync reads nothing", r["unchanged"] == 3 and not (r["added"] or r["updated"] or r["removed"]), str(r))
        (data / "beta.md").write_text((data / "beta.md").read_text() + "\n\nA new closing line about visas.", encoding="utf-8")
        r = ingest.sync(store, str(data), quiet=True)
        check("changed file is updated", r["updated"] == ["beta.md"] and r["unchanged"] == 2, str(r))
        moved = data / "it's here.txt"
        keep = moved.read_text()
        moved.unlink()
        r = ingest.sync(store, str(data), quiet=True)
        check("removed file (with a quote in its name) leaves the store", r["removed"] == ["it's here.txt"], str(r))
        check("its chunks are gone", all(x["file"] != "it's here.txt" for x in store.all_rows()))
        moved.write_text(keep, encoding="utf-8")
        idx = rag.open_collection(str(data))
        hits = idx.retrieve(queries[0], files=["alpha.txt"])
        check("file filter returns only that file",
              len(hits) == 5 and all(idx.chunks[i].metadata["source_file"] == "alpha.txt" for i in hits))
        use("memory", tmp / "store")
        mem2 = rag.open_collection(str(data))
        check("filter matches memory", hits == mem2.retrieve(queries[0], files=["alpha.txt"]))
        # put beta.md back for the next backend
        (data / "beta.md").write_text((data / "beta.md").read_text().replace("\n\nA new closing line about visas.", ""),
                                      encoding="utf-8")
    tmp.unlink()
    shutil.rmtree(real_tmp, ignore_errors=True)


def size_of(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def real(data_dir: str) -> None:
    sets = ["questions.json", "reviewed_questions.json", "heldout3_questions.json", "heldout_tables_questions.json"]
    questions = []
    for s in sets:
        path = ROOT / "tests" / s
        if path.exists():
            questions += [q["question"] for q in json.loads(path.read_text(encoding="utf-8"))]
    print(f"{len(questions)} questions from {', '.join(sets)}")

    use("memory", config.STORE_DIR)
    t = time.time()
    mem = rag.open_collection(data_dir)
    t_mem = time.time() - t
    qvecs = {q: rag.embed_query(q) for q in questions}   # embed once, reuse for every backend
    rag.embed_query = lambda q: qvecs[q] if q in qvecs else _embed(q)
    want = {q: mem.retrieve(q) for q in questions}
    print(f"memory index: {len(mem.chunks)} chunks, start {t_mem:.1f} s")

    tmp = Path(tempfile.mkdtemp())
    rows = []
    for kind in BACKENDS:
        use(kind, tmp / kind)
        t = time.time()
        idx = rag.open_collection(data_dir)
        t_first = time.time() - t
        t = time.time()
        idx = rag.open_collection(data_dir)
        t_next = time.time() - t
        diff = first_difference(idx.chunks, mem.chunks)
        t = time.time()
        got = {q: idx.retrieve(q) for q in questions}
        t_search = (time.time() - t) / max(1, len(questions)) * 1000
        differ = [q for q in questions if got[q] != want[q]]
        same_set = sum(set(got[q]) == set(want[q]) for q in differ)
        print(f"\n-- {kind}")
        check("same chunks and order as memory", not diff, diff)
        check(f"same top-5 for all {len(questions)} questions", not differ,
              f"{len(differ)} differ ({same_set} of them only in order)")
        for q in differ[:5]:
            print(f"      {q[:70]}\n        memory {want[q]}\n        {kind:<6} {got[q]}")
        rows.append((kind, t_first, t_next, t_search, size_of(tmp / kind) / 1e6, len(differ)))
    print(f"\n{'store':<8} {'first start':>12} {'next start':>11} {'ms/search':>10} {'MB on disk':>11} {'top-5 differ':>13}")
    print(f"{'memory':<8} {t_mem:>11.1f}s {t_mem:>10.1f}s {'':>10} {'':>11} {0:>13}")
    for kind, a, b, s, mb, d in rows:
        print(f"{kind:<8} {a:>11.1f}s {b:>10.1f}s {s:>10.1f} {mb:>11.1f} {d:>13}")
    shutil.rmtree(tmp, ignore_errors=True)


_embed = rag.embed_query

if __name__ == "__main__":
    if "--real" in sys.argv:
        real(sys.argv[sys.argv.index("--real") + 1] if len(sys.argv) > sys.argv.index("--real") + 1 else "data")
    else:
        offline()
    print(f"\n{failures} failure(s)")
    sys.exit(1 if failures else 0)
