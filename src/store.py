"""Step 5: keep chunks and their vectors in a database on disk.

Before this step every start read every PDF again (pypdf, OCR, tables), chunked it and
loaded vectors from a cache file. With a store, a start reads only files that are new
or changed (ingest.py), and the rest comes from the database.

One small interface (Store) and one backend, chosen by config.STORE or RAG_STORE:

    lancedb  LanceDB (Apache-2.0), a folder of files, no server (the default)
    memory   no database: everything is rebuilt at each start (the behaviour before #5)

Chroma was tested too (2026-12-05, 615 chunks, 138 questions): both gave exactly the same
top-5 as the memory index. LanceDB was kept: half the disk space (6.8 vs 13.5 MB), the
same speed, and far fewer dependencies (Chroma's broke the web search package's pin).

What is stored per chunk: its id, file name, the file's "key" (content hash plus the
reading settings, so a change of settings re-reads the file), its position (for the
original order), its text, all its metadata (as JSON) and its normalised vector.

Search is cosine similarity, best first. LanceDB without an ANN index searches every
vector (exact), so results match the memory index; tests/test_store.py checks that.
"""
import json
import threading
from pathlib import Path

import numpy as np

TABLE = "chunks"


class Store:
    """The interface. rows: dicts with id, file, file_key, order, text, meta (dict), vector."""

    def file_keys(self) -> dict[str, str]:
        """{file name: file key} for every file in the store."""
        raise NotImplementedError

    def add(self, rows: list[dict]) -> None:
        raise NotImplementedError

    def delete_file(self, file: str) -> None:
        raise NotImplementedError

    def all_rows(self) -> list[dict]:
        """Every row, in document order (file order, then position in the file)."""
        raise NotImplementedError

    def search(self, query_vec: np.ndarray, k: int, files: list[str] | None = None) -> list[str]:
        """Ids of the k closest chunks, best first; files limits the search to those files."""
        raise NotImplementedError


def _sorted(rows: list[dict]) -> list[dict]:
    # order = [path parts relative to the data folder, position of the chunk in its file]
    return sorted(rows, key=lambda r: (list(r["order"][0]), int(r["order"][1])))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


class LanceStore(Store):
    def __init__(self, folder: Path):
        import lancedb
        folder.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(folder))
        try:
            self.table = self.db.open_table(TABLE)
        except Exception:   # no table yet: created by the first add()
            self.table = None

    @staticmethod
    def _quote(text: str) -> str:
        return "'" + text.replace("'", "''") + "'"

    def _read(self, columns: list[str]) -> list[dict]:
        if self.table is None:
            return []
        return self.table.to_arrow().select(columns).to_pylist()

    def file_keys(self) -> dict[str, str]:
        return {r["file"]: r["file_key"] for r in self._read(["file", "file_key"])}

    def add(self, rows: list[dict]) -> None:
        if not rows:
            return
        data = [{"id": r["id"], "file": r["file"], "file_key": r["file_key"],
                 "order": json.dumps(r["order"]), "text": r["text"],
                 "meta": json.dumps(r["meta"], ensure_ascii=False, default=str),
                 "vector": _unit(r["vector"]).tolist()} for r in rows]
        if self.table is None:
            self.table = self.db.create_table(TABLE, data=data)
        else:
            self.table.add(data)

    def delete_file(self, file: str) -> None:
        if self.table is not None:
            self.table.delete(f"file = {self._quote(file)}")

    def all_rows(self) -> list[dict]:
        rows = self._read(["id", "file", "file_key", "order", "text", "meta", "vector"])
        return _sorted([{**r, "order": json.loads(r["order"]), "meta": json.loads(r["meta"])} for r in rows])

    def search(self, query_vec, k, files=None) -> list[str]:
        if self.table is None:
            return []
        q = self.table.search(_unit(query_vec).tolist()).distance_type("cosine").limit(k)
        if files:
            q = q.where("file IN (" + ", ".join(self._quote(f) for f in files) + ")")
        # One search at a time: research gatherers search side by side (src/workers.py), and a
        # search takes milliseconds, so this costs nothing and avoids sharing the table across threads.
        with _search_lock:
            return [r["id"] for r in q.select(["id", "_distance"]).to_list()]


_search_lock = threading.Lock()


def open_store(kind: str, folder: Path) -> Store:
    if kind == "lancedb":
        return LanceStore(folder)
    raise ValueError(f"Unknown store {kind!r}: use lancedb or memory (config.STORE)")
