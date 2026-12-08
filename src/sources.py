"""The library's "sources in" layer: add, list, remove and undo, for files and web pages alike.

    python src/project.py add physics ~/Books/notes.pdf                     a file
    python src/project.py add physics https://example.edu/notes/zener.html   a web page
    python src/project.py sources physics                                   what is in it
    python src/project.py remove physics web/example.edu-notes-zener.md
    python src/project.py undo physics
In the tutor and the chat: /library add|list|remove|undo|crawl|refresh (/web-import is the same).

History: every add, crawl, refresh and remove is one line in <collection>/.library-history.jsonl,
and a file's earlier copy is kept in <collection>/.history/ before it is overwritten. `undo`
reverses the last change; run it again to go back further. Nothing is deleted: removed or undone
files are moved to removed/<collection>/. Neither file is ever read as a document.

Web pages that the study guide or the tutor found are added automatically (config.AUTO_WEB,
env RAG_AUTO_WEB=0 turns it off) and marked "added automatically" in collection.json.
"""
import contextlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import project as projects  # noqa: E402
from loader import SUPPORTED  # noqa: E402

JOURNAL = ".library-history.jsonl"
HISTORY = ".history"
AUTO_MARK = "added automatically"
_active: dict | None = None     # the change being recorded


class SourceError(Exception):
    pass


# ---------- recording ----------

@contextlib.contextmanager
def recording(folder: Path, kind: str, what: str):
    """Record the file writes inside this block as one change that `undo` reverses.
    Nested blocks (an add inside a crawl or a study build) join the outer change."""
    global _active
    if _active is not None:
        yield _active
        return
    _active = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "what": what, "files": []}
    try:
        yield _active
    finally:
        entry, _active = _active, None
        if entry["files"]:
            with (folder / JOURNAL).open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def about_of(folder: Path, name: str):
    return (projects.read_settings(folder).get("files", {}).get(name) or {}).get("about")


def set_about(folder: Path, name: str, about) -> None:
    """The file's "about" line in collection.json (None removes it)."""
    settings = projects.read_settings(folder)
    files = settings.setdefault("files", {})
    if about is None:
        if name in files:
            files[name].pop("about", None)
            if not files[name]:
                del files[name]
    else:
        files.setdefault(name, {})["about"] = about
    projects.write_settings(folder, settings)


def _note_write(folder: Path, target: Path) -> None:
    """Remember what was at target (and its about line) before it is written."""
    if _active is None:
        return
    rec = {"path": str(target.relative_to(folder)), "about_before": about_of(folder, target.name), "backup": None}
    if target.exists():
        hist = folder / HISTORY
        hist.mkdir(exist_ok=True)
        backup = hist / f"{target.name}.{time.strftime('%Y%m%d-%H%M%S')}-{len(_active['files'])}.bak"
        shutil.copy2(target, backup)
        rec["backup"] = backup.name
    _active["files"].append(rec)


def write_text(folder: Path, target: Path, content: str, about: str | None) -> None:
    """Write a text source (a saved web page) and its about line, recorded for undo."""
    _note_write(folder, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    if about is not None:
        set_about(folder, target.name, about)


def _journal(folder: Path) -> list[dict]:
    path = folder / JOURNAL
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def removed_dir(folder: Path) -> Path:
    return projects.library_root().parent / "removed" / folder.name


def _move_out(folder: Path, target: Path) -> Path:
    dest = removed_dir(folder)
    dest.mkdir(parents=True, exist_ok=True)
    moved = dest / f"{time.strftime('%Y%m%d-%H%M%S')}-{target.name}"
    n = 2
    while moved.exists():
        moved = dest / f"{time.strftime('%Y%m%d-%H%M%S')}-{n}-{target.name}"
        n += 1
    shutil.move(str(target), moved)
    return moved


# ---------- the actions ----------

def add_files(folder: Path, paths: list[str], replace: bool = False) -> list[str]:
    """Copy documents into the collection, recorded for undo. One line per file."""
    report = []
    with recording(folder, "add", ", ".join(Path(p).name for p in paths)[:200]):
        for p in map(Path, paths):
            p = p.expanduser()
            target = folder / p.name
            if not p.is_file():
                report.append(f"skipped {p}: not a file")
            elif p.suffix.lower() not in SUPPORTED:
                report.append(f"skipped {p.name}: only {', '.join(sorted(SUPPORTED))} can be read")
            elif target.exists() and not replace:
                report.append(f"skipped {p.name}: already in the collection (use --replace to update it)")
            else:
                _note_write(folder, target)
                shutil.copy2(p, target)
                report.append(f"added {p.name}")
    return report


def add(folder: Path, item: str, replace: bool = False, auto: bool = False) -> str:
    """Add a file path or a web address."""
    if item.startswith(("http://", "https://")):
        import webimport
        try:
            return webimport.add(folder, webimport.check_url(item), auto=auto)
        except webimport.WebImportError as err:
            raise SourceError(str(err))
    return "\n".join(add_files(folder, [item], replace))


def remove(folder: Path, name: str) -> str:
    """Move one source (a file, or a saved web page such as web/x.md) out to removed/."""
    rel = Path(name)
    target = folder / rel
    if not target.is_file():
        target = folder / "web" / rel.name
    if not target.is_file() or target.suffix.lower() not in SUPPORTED or \
            any(part.startswith(".") for part in target.relative_to(folder).parts):
        raise SourceError(f"{name!r} is not a source in {folder.name}; `list` shows them")
    about = about_of(folder, target.name)
    rel_path = str(target.relative_to(folder))
    moved = _move_out(folder, target)
    set_about(folder, target.name, None)
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": "remove", "what": rel_path,
             "files": [{"path": rel_path, "about_before": about, "moved_to": str(moved)}]}
    with (folder / JOURNAL).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return f"Moved {rel_path} out of {folder.name} to {moved}. `undo` puts it back."


def last_change(folder: Path) -> dict | None:
    j = _journal(folder)
    return j[-1] if j else None


def describe_change(entry: dict) -> str:
    lines = [f"Last change: {entry['kind']} {entry['what']} ({entry['time']})"]
    for f in entry["files"]:
        if entry["kind"] == "remove":
            lines.append(f"  {f['path']}: put back")
        elif f.get("backup"):
            lines.append(f"  {f['path']}: back to the copy from before")
        else:
            lines.append(f"  {f['path']}: moved out to removed/ (it was new)")
    return "\n".join(lines)


def undo(folder: Path) -> str:
    """Reverse the last recorded change."""
    j = _journal(folder)
    if not j:
        return "Nothing to undo."
    entry, report = j[-1], []
    for f in reversed(entry["files"]):
        target = folder / f["path"]
        name = target.name
        if entry["kind"] == "remove":
            src = Path(f["moved_to"])
            if src.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), target)
                report.append(f"{f['path']}: put back")
            else:
                report.append(f"{f['path']}: could not put back ({src} is gone)")
        elif f.get("backup"):
            if target.exists():
                shutil.copy2(target, folder / HISTORY / f"{name}.{time.strftime('%Y%m%d-%H%M%S')}-undone.bak")
            shutil.copy2(folder / HISTORY / f["backup"], target)
            report.append(f"{f['path']}: earlier copy restored")
        elif target.exists():
            report.append(f"{f['path']}: moved to {_move_out(folder, target)}")
        set_about(folder, name, f.get("about_before"))
    (folder / JOURNAL).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in j[:-1]),
                                  encoding="utf-8")
    return "\n".join([f"Undid: {entry['kind']} {entry['what']}"] + report)


def list_sources(folder: Path) -> str:
    """Every source in the collection: files, then web pages with their address and date."""
    import webimport
    settings = projects.read_settings(folder).get("files", {})
    files = [p for p in projects.files(folder) if not p.relative_to(folder).parts[0] == webimport.WEB_FOLDER]
    pages = webimport.saved_pages(folder)
    lines = [f"Sources in {folder.name} ({len(files)} file(s), {len(pages)} web page(s)):"]
    lines += [f"  {p.relative_to(folder)}" for p in files]
    for p, h in pages:
        auto = " [added automatically]" if AUTO_MARK in str((settings.get(p.name) or {}).get("about", "")) else ""
        lines.append(f"  {p.relative_to(folder)}  {h['source_url']}  (fetched {h['fetched']}){auto}")
    last = last_change(folder)
    if last:
        lines.append(f"Last change: {last['kind']} {last['what'][:80]} ({last['time']}); `undo` reverses it.")
    return "\n".join(lines)


# ---------- web pages found by a web search (study guide, tutor) ----------

def add_found_pages(folder: Path, urls: list[str], why: str, limit: int = 3) -> list[Path]:
    """Add up to `limit` pages that a web search found, marked as added automatically.
    Pages that cannot be fetched (robots.txt, errors, JavaScript-only) are skipped."""
    import webimport
    saved = []
    for url in urls[:limit]:
        try:
            path = webimport.add_page(folder, webimport.check_url(url), auto=True, why=why)
            saved.append(path)
        except webimport.WebImportError as err:
            print(f"[sources] not added {url}: {err}", file=sys.stderr)
    return saved


def quote_from_pages(paths: list[Path], question: str) -> dict | None:
    """Answer a question from these saved pages only, word for word (the normal search on a small
    index of just these pages). Returns {quote, file, url, fetched, title} or None."""
    import rag
    from chunker import chunk_documents
    from loader import load_file
    docs = []
    for p in paths:
        pieces, _ = load_file(p)
        docs += pieces
    if not docs:
        return None
    chunks = chunk_documents(docs)
    if not chunks:
        return None
    index = rag.Index(chunks, {})
    saved = list(__import__("meter")._calls)
    try:
        r = rag.answer_question(index, question)
    finally:
        __import__("meter")._calls[:] = saved + __import__("meter")._calls
    if r.get("status") != "answered" or not r.get("evidence"):
        return None
    e = r["evidence"][0]
    import webimport
    if not e.get("url") or any(webimport.link_heavy(line) for line in r["answer"].splitlines()):
        return None     # a menu or link list is not an answer
    quote = webimport.plain_links(r["answer"]).strip()
    if len(re.findall(r"[^\W\d_]{2,}", quote)) < 4:
        return None
    return {"quote": quote, "file": e.get("file"), "url": e["url"], "fetched": e.get("fetched")}
