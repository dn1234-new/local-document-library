"""Offline check of library.documents_key(), which the chat and MCP servers use to notice new,
changed or removed documents before each question.   python tests/test_reload.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from library import documents_key  # noqa: E402

failures = 0


def check(name, ok):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


d = Path(tempfile.mkdtemp())
(d / "a.txt").write_text("first")
k1 = documents_key(str(d))
check("same folder, same key", documents_key(str(d)) == k1)
(d / "b.pdf").write_bytes(b"%PDF-1.4")
k2 = documents_key(str(d))
check("an added document changes the key", k2 != k1)
time.sleep(0.01)
(d / "a.txt").write_text("first, edited")
k3 = documents_key(str(d))
check("an edited document changes the key", k3 != k2)
(d / "b.pdf").unlink()
check("a removed document changes the key", documents_key(str(d)) != k3)
k4 = documents_key(str(d))
(d / "notes.json").write_text("{}")
(d / ".hidden.txt").write_text("x")
(d / ".cache").mkdir()
(d / ".cache" / "c.txt").write_text("x")
check("unsupported, hidden files and hidden folders are ignored", documents_key(str(d)) == k4)
(d / "physics").mkdir()
(d / "physics" / "collection.json").write_text("{}")
check("a collection.json counts (it holds settings)", documents_key(str(d)) != k4)

# The chat server's watcher: what changed, and the note at the top of an answer.
import server  # noqa: E402
import progress  # noqa: E402
old = (("a.pdf", 1, 1), ("b.pdf", 2, 2))
new = (("a.pdf", 1, 1), ("b.pdf", 3, 3), ("c.pdf", 4, 4))
check("watcher names new and changed files",
      server._changes(old, new) == ["c.pdf (new)", "b.pdf (changed)"])
check("watcher names removed files", server._changes(new, old[:1]) == ["b.pdf (removed)", "c.pdf (removed)"])
server._status.update(indexing=["c.pdf (new)"], announce=None)
progress.CURRENT = {"what": "Embedding", "done": 40, "total": 100}
note = server.status_note()
check("while indexing, answers say so with progress", "Indexing c.pdf (new) (embedding 40% done)" in note)
server._status.update(indexing=None, announce=["c.pdf (new)"])
progress.CURRENT = None
check("the next answer says the index was updated", "Index updated: c.pdf (new)" in server.status_note())
check("only once", server.status_note() == "")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
