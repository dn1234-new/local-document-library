"""Step 5: bring the store (store.py) in line with the files in the data folder.

    python src/ingest.py data                    # add new and changed files, drop removed ones
    python src/ingest.py data --rebuild          # empty the store and read every file again
    python src/ingest.py data --remove NAME.pdf  # take one file out of the store (the file stays on disk)
    python src/ingest.py collections/investing --name investing   # one collection of a library (#6)

rag.open_collection() runs the same sync at every start, so running this by hand is
only needed to see what changed, to rebuild, or to remove a file without deleting it.

A file is read again when its "key" changes: the hash of its bytes plus the settings
that change its chunks (reader version, tables on/off, chunk size and overlap, the
embedding model). Unchanged files are not opened at all, which is what makes a start
fast. A file removed from the folder is removed from the store. A file that cannot be
read is removed too (its old chunks may be wrong), and the error is reported.

Chunk vectors come from the embedding cache by chunk text (ingest.chunk_vectors), so
re-reading a file that did not really change embeds nothing new.
"""
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_documents  # noqa: E402
from config import EMBED_MODEL, PDF_TEXT, STORE, STORE_DIR, TABLES, prefixes_for  # noqa: E402
from loader import load_file, supported_files  # noqa: E402
from progress import Progress  # noqa: E402

CACHE = ROOT / "tests" / "experiment_cache"
EMBED_BATCH = 32   # chunks per call to the embedding model
SAVE_EVERY = 60    # seconds between saves of the embedding cache during a long embedding run
READER_VERSION = 4   # bump when loader/tables/chunker output changes, so every file is read again


def settings_key() -> str:
    pdf = "" if PDF_TEXT == "pypdf" else f"|pdf={PDF_TEXT}"   # the old key stays the same for pypdf
    return f"r{READER_VERSION}|tables={int(TABLES)}{pdf}|{DEFAULT_CHUNK_SIZE}/{DEFAULT_CHUNK_OVERLAP}|{EMBED_MODEL}"


def file_key(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest() + "|" + settings_key()


def _save_cache(path: Path, cache: dict) -> None:
    """Write the embedding cache whole to a temporary file, then swap it in, so a stop while
    saving never leaves a broken cache."""
    if not cache:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
    os.replace(tmp, path)


def chunk_vectors(chunks) -> np.ndarray:
    """Normalised vectors for chunks, from the cache keyed by the hash of each chunk's text.
    Only chunks whose text is not in the cache are embedded (and added to it)."""
    from embedder import embed_texts
    model = EMBED_MODEL.replace(":", "_")
    path = CACHE / f"{model}_chunks.npz"
    cache: dict = {}
    if path.exists():
        data = np.load(path, allow_pickle=False)
        cache = dict(zip(data["keys"].tolist(), data["vectors"]))
    keys = [hashlib.sha1(c.page_content.encode("utf-8")).hexdigest() for c in chunks]
    old = CACHE / f"{model}_plain.npz"   # one-time import of the earliest cache, keyed by chunk id
    if not cache and old.exists():
        earlier = np.load(old)
        if list(earlier["ids"]) == [c.metadata["chunk_id"] for c in chunks]:
            cache = dict(zip(keys, earlier["vectors"]))
    text_of = dict(zip(keys, (c.page_content for c in chunks)))
    missing = [k for k in dict.fromkeys(keys) if k not in cache]
    if missing:
        prefix = prefixes_for(EMBED_MODEL)["document"]
        print(f"Embedding {len(missing):,} new chunks (the rest are cached)...", file=sys.stderr, flush=True)
        progress = Progress("Embedding", len(missing), "chunks")
        saved = time.monotonic()
        for start in range(0, len(missing), EMBED_BATCH):
            part = missing[start:start + EMBED_BATCH]
            for k, v in zip(part, embed_texts([prefix + text_of[k] for k in part])):
                cache[k] = v
            progress.update(start + len(part))
            if time.monotonic() - saved >= SAVE_EVERY and start + len(part) < len(missing):
                _save_cache(path, cache)   # a stop part-way keeps what is done; the next start goes on from here
                saved = time.monotonic()
    if missing or not path.exists():
        _save_cache(path, cache)
    if not keys:
        return np.zeros((0, 1), dtype=np.float32)
    mat = np.stack([cache[k] for k in keys]).astype(np.float32)
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


def _rows(path: Path, data_dir: Path, key: str, chunks, vectors) -> list[dict]:
    rel = path.relative_to(data_dir)
    return [{"id": f"{rel.as_posix()}#{n}", "file": rel.as_posix(), "file_key": key,
             "order": [list(rel.parts), n], "text": c.page_content, "meta": dict(c.metadata),
             "vector": v} for n, (c, v) in enumerate(zip(chunks, vectors))]


def sync(store, data_dir: str, quiet: bool = False) -> dict:
    """Add new and changed files, remove missing or unreadable ones.
    Returns {"added": [...], "updated": [...], "removed": [...], "unchanged": n, "report": [...]}
    where report has a loader entry for every file read this time."""
    folder = Path(data_dir)   # as given, like load_documents: chunk metadata keeps the same "source" path
    stored = store.file_keys()
    result = {"added": [], "updated": [], "removed": [], "unchanged": 0, "report": []}
    on_disk = set()
    for path in supported_files(str(folder)):
        rel = path.relative_to(folder).as_posix()
        on_disk.add(rel)
        key = file_key(path)
        if stored.get(rel) == key:
            result["unchanged"] += 1
            continue
        if not quiet:
            size = path.stat().st_size / 1e6
            big = f", {size:.0f} MB, this can take a few minutes" if size >= 10 else ""
            print(f"Reading {rel} ({'changed' if rel in stored else 'new'}{big})...", file=sys.stderr, flush=True)
        pieces, entry = load_file(path)
        result["report"].append(entry)
        chunks = chunk_documents(pieces)
        store.delete_file(rel)
        if entry["error"] or not chunks:
            if rel in stored:
                result["removed"].append(rel)
            continue
        store.add(_rows(path, folder, key, chunks, chunk_vectors(chunks)))
        result["updated" if rel in stored else "added"].append(rel)
    for rel in stored:
        if rel not in on_disk:
            store.delete_file(rel)
            result["removed"].append(rel)
    return result


def open_default_store(name: str | None = None):
    """The store for one collection. name None: the single data/ collection (the folder used before #6)."""
    from store import open_store
    folder = STORE_DIR / STORE / EMBED_MODEL.replace(":", "_")
    return open_store(STORE, folder / "collections" / name if name else folder)


def main(args: list[str]) -> None:
    if STORE == "memory":
        sys.exit("config.STORE is 'memory' (no database). Set RAG_STORE=lancedb.")
    data_dir = next((a for a in args if not a.startswith("--")), str(ROOT / "data"))
    name = args[args.index("--name") + 1] if "--name" in args else None
    store = open_default_store(name)
    if "--remove" in args:
        name = args[args.index("--remove") + 1]
        store.delete_file(name)
        print(f"Removed {name} from the store (it is read again at the next sync if it is still in {data_dir}).")
        return
    if "--rebuild" in args:
        for rel in list(store.file_keys()):
            store.delete_file(rel)
    r = sync(store, data_dir)
    for e in r["report"]:
        if e["error"]:
            print(f"Warning: could not read {e['file']}: {e['error']}", file=sys.stderr)
    print(f"added {len(r['added'])}, updated {len(r['updated'])}, removed {len(r['removed'])}, "
          f"unchanged {r['unchanged']}")
    for what in ("added", "updated", "removed"):
        for f in r[what]:
            print(f"  {what}: {f}")


if __name__ == "__main__":
    main(sys.argv[1:])
