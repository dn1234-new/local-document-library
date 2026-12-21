"""Step 6: several document collections, and routing a question to the right one.

Layout. A library folder holds one sub-folder per collection, each with its own documents
and its own optional collection.json (description, per-file "about" lines, condition groups):

    collections/
      membership/   handbook.pdf  faq.pdf  collection.json
      investing/    fee.pdf    collection.json
      ...

A folder with documents directly in it (like data/) is ONE collection, so everything that
worked with data/ works as before. open_library() accepts either.

Routing (no language model, no extra tokens):
  1. The question is embedded once and compared with every chunk of every collection.
  2. Each collection's score is its best chunk similarity.
  3. If the best collection leads the second by at least ROUTE_MARGIN, the question goes there.
     Otherwise every collection is searched together, as one index (the way data/ worked
     before #6), with no question asked. The answer still names the file and page it came from.
  4. "@name question", the collection= argument, or a reply that names a collection skips routing.
ROUTE_MARGIN 0.06 was chosen from the #6 run (tests/test_routing.py); the fresh set
tests/heldout_routing_questions.json checks it once.
"""
import hashlib
import os
import re
import sys
import threading
from pathlib import Path

import numpy as np

import meter
import outline
import rag
import topic
import tracer
from config import ROUTE_MARGIN
from loader import SUPPORTED

OVERVIEW = os.environ.get("RAG_OVERVIEW", "1") != "0"   # whole-document questions answered from outlines
PRIVATE = "my-documents"   # a user's own documents in multi-user mode (src/tenancy.py)
ALL = "all collections"   # result["collection"] when every collection was searched together

_AT = re.compile(r"^\s*@([\w-]+)\s*:?\s*(.*)$", re.S)


def collection_folders(root: str) -> dict[str, Path]:
    """{name: folder}. Sub-folders with documents are collections; a folder with documents
    directly in it is a single collection named after the folder."""
    root_path = Path(root)
    direct = [p for p in root_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED]
    if direct:
        return {root_path.resolve().name: root_path}
    subs = {}
    for d in sorted(p for p in root_path.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        if any(f.is_file() and f.suffix.lower() in SUPPORTED for f in d.rglob("*")):
            subs[d.name] = d
    return subs


class Library:
    def __init__(self, indexes: dict[str, "rag.Index"]):
        self.indexes = indexes
        self.names = list(indexes)
        self._all = None   # every collection as one index, built the first time it is needed
        self._all_lock = threading.Lock()   # two questions at once must not build it twice

    @property
    def all_index(self) -> "rag.Index":
        """All collections' chunks and vectors in one in-memory index (no store, exact search).
        Settings are merged; a collection's top-level condition groups apply only to its own files."""
        with self._all_lock:
            return self._build_all()

    def _build_all(self) -> "rag.Index":
        if self._all is None:
            if len(self.indexes) == 1:
                self._all = next(iter(self.indexes.values()))
            else:
                with tracer.span("build_all_index"):   # once per start, the first time it is needed
                    chunks = [c for ix in self.indexes.values() for c in ix.chunks]
                    vectors = np.vstack([ix.vectors for ix in self.indexes.values()])
                    self._all = rag.Index(chunks, merge_settings(self.indexes), vectors=vectors)
        return self._all

    # ---------- routing ----------

    def scores(self, question: str) -> dict[str, float]:
        """Best chunk similarity of the question in each collection, highest first."""
        q = rag.embed_query(question)
        q = q / np.linalg.norm(q)
        s = {n: float(np.max(ix.vectors @ q)) for n, ix in self.indexes.items()}
        return dict(sorted(s.items(), key=lambda kv: -kv[1]))

    def named_in(self, text: str | None) -> str | None:
        """A collection named in a short reply such as "investing" or "the physics one"."""
        if not text:
            return None
        words = set(re.findall(r"[\w-]+", text.lower()))
        hits = [n for n in self.names if n.lower() in words]
        return hits[0] if len(hits) == 1 else None

    def route(self, question: str, extra_context: str | None = None,
              collection: str | None = None) -> dict:
        """{"collection": name or None, "question": question without "@name",
            "extra_context": what is left of the user's detail, "scores": {...}, "how": ...}"""
        m = _AT.match(question)
        if m and m.group(1) in self.indexes:
            return {"collection": m.group(1), "question": m.group(2).strip(), "extra_context": extra_context,
                    "scores": {}, "how": "named"}
        if collection in self.indexes:
            return {"collection": collection, "question": question, "extra_context": extra_context,
                    "scores": {}, "how": "chosen"}
        if len(self.names) == 1:
            return {"collection": self.names[0], "question": question, "extra_context": extra_context,
                    "scores": {}, "how": "only"}
        named = self.named_in(extra_context)
        if named:   # the reply to "which documents?"
            return {"collection": named, "question": question, "extra_context": None, "scores": {}, "how": "reply"}
        scores = self.scores(question)
        (first, s1), (second, s2) = list(scores.items())[:2]
        chosen = first if s1 - s2 >= ROUTE_MARGIN else ALL
        return {"collection": chosen, "question": question, "extra_context": extra_context,
                "scores": {n: round(v, 4) for n, v in scores.items()}, "how": "score" if chosen != ALL else "all"}

    def about(self, name: str) -> str:
        ix = self.indexes[name]
        desc = (ix.settings or {}).get("description", "")
        if desc:
            return desc
        files = sorted({c.metadata.get("source_file", "?") for c in ix.chunks})
        return ", ".join(files[:3]) + (" ..." if len(files) > 3 else "")

    # ---------- answering ----------

    def answer(self, question: str, extra_context: str | None = None, collection: str | None = None) -> dict:
        """rag.answer_question on the routed collection, or on all collections together when no
        collection clearly leads. The result also has "collection" (a name, or ALL), "route",
        and "trace_id" (its record in logs/traces.jsonl, see tracer.py)."""
        tracer.start(question, extra_context=extra_context, asked_collection=collection)
        try:
            if OVERVIEW and not extra_context and not topic.wants_summary(question):
                with tracer.span("overview") as sp:
                    kind = outline.is_overview(question, rag.ask, rag.parse)
                    sp["kind"] = kind
                    result = self.overview(question, kind, collection) if kind else None
                    sp["answered"] = bool(result)
                if result:
                    result["trace_id"] = tracer.finish(result)
                    return result
            with tracer.span("route") as sp:
                r = self.route(question, extra_context, collection)
                sp["how"], sp["collection"] = r["how"], r["collection"]
            name = r["collection"]
            index = self.all_index if name == ALL else self.indexes[name]
            result = None
            if OVERVIEW and not r["extra_context"]:
                meter.reset()   # "how does X work" where X names a chapter: answered from that chapter
                result = topic.answer(index, r["question"])
                if result:
                    result["tokens"] = meter.snapshot()
            if result is None:
                result = rag.answer_question(index, r["question"], extra_context=r["extra_context"])
        except Exception as exc:
            tracer.finish(error=exc)
            raise
        result["collection"] = name
        result["route"] = r
        result["trace_id"] = tracer.finish(result)
        return result

    def overview(self, question: str, kind: str, collection: str | None = None) -> dict | None:
        """The answer to a question about a whole document (src/outline.py), or None to search as usual."""
        indexes = {collection: self.indexes[collection]} if collection in self.indexes else self.indexes
        meter.reset()
        picked = outline.pick_document(question, indexes, private=PRIVATE if PRIVATE in indexes else None)
        base = {"answer_mode": "outline", "evidence": [], "route": {"how": "overview", "kind": kind}}
        if isinstance(picked, list):
            names = [f for _, f in picked]
            shown = "\n".join(f"- {f}" for f in names[:20]) + (f"\n- ... and {len(names) - 20} more" if len(names) > 20 else "")
            return {**base, "status": "clarify", "collection": ALL, "tokens": meter.snapshot(),
                    "answer": f"Which document do you mean? Name it in your question:\n\n{shown}"}
        name, file = picked
        missing = outline.missing_name(question, indexes[name], file)
        if missing:
            names = ", ".join(f for _, f in outline.files_in(indexes)[:20])
            return {**base, "status": "unsure", "collection": name, "tokens": meter.snapshot(),
                    "answer": f"I cannot find “{missing}” in the documents you can search ({names}). "
                              "If it is someone else's private document, only they can ask about it; "
                              "add your own copy to ask about it here."}
        o = outline.outline(indexes[name], file)
        if not o["items"]:
            if kind == "summary":
                return None   # no outline: the usual search may still find an introduction
            return {**base, "status": "unsure", "collection": name, "tokens": meter.snapshot(),
                    "answer": f"I could not find a contents page, bookmarks or chapter headings in {file}, "
                              "so I cannot list its contents. Ask about a topic in it instead."}
        listing = outline.render(o)
        if kind == "contents":
            return {**base, "status": "answered", "collection": name, "tokens": meter.snapshot(),
                    "answer": f"**Contents of {file}** (from its {o['how']}):\n\n{listing}"}
        written = outline.summarize(question, indexes[name], file, o)
        if not written:
            return {**base, "status": "answered", "collection": name, "tokens": meter.snapshot(),
                    "answer": f"I could not write a checked summary, but this is what **{file}** covers "
                              f"(from its {o['how']}):\n\n{listing}"}
        return {**base, "status": "answered", "collection": name, "tokens": meter.snapshot(),
                "answer": f"{written}\n\n**What {file} covers** (from its {o['how']}):\n\n{listing}"}

    def index_for(self, question: str) -> "rag.Index":
        """The index a question routes to (used for context lines such as the web search query)."""
        r = self.route(question)
        return self.all_index if r["collection"] == ALL else self.indexes[r["collection"]]

    @property
    def chunks(self):
        return [c for ix in self.indexes.values() for c in ix.chunks]


def merge_settings(indexes: dict[str, "rag.Index"]) -> dict:
    """One settings dict for searching every collection together. Descriptions are joined,
    file sections and clarify wording merged. A group defined at a collection's top level
    applies to every file of THAT collection only. If two collections define a group with the
    same name differently, the first one is kept and a warning is printed."""
    merged = {"description": "", "condition_groups": {}, "clarify": {}, "files": {}, "group_files": {}}
    descriptions = []
    for name, ix in indexes.items():
        st = ix.settings or {}
        if st.get("description"):
            descriptions.append(f"{name}: {st['description']}")
        own_files = {c.metadata.get("source_file") for c in ix.chunks} - {None}
        for g, values in st.get("condition_groups", {}).items():
            if g in merged["condition_groups"] and merged["condition_groups"][g] != values:
                print(f"[library] condition group '{g}' differs between collections; using the first",
                      file=sys.stderr)
                continue
            merged["condition_groups"][g] = values
            files = st.get("group_files", {}).get(g)
            merged["group_files"].setdefault(g, set()).update(own_files if files is None else files)
        for g, q in st.get("clarify", {}).items():
            merged["clarify"].setdefault(g, q)
        merged["files"].update(st.get("files", {}))
    merged["description"] = "; ".join(descriptions)
    return merged


def store_name(folder: Path) -> str | None:
    """One store per document folder: its name plus a short hash of its full path, so two folders
    with the same name never share a store. The project's data/ keeps the store it had before #6."""
    full = Path(folder).resolve()
    if full == (Path(__file__).resolve().parents[1] / "data").resolve():
        return None
    return f"{full.name}-{hashlib.sha1(str(full).encode('utf-8')).hexdigest()[:8]}"


def documents_key(root: str) -> tuple:
    """Name, size and change time of every document and collection.json under root. Cheap
    (no file is read), so a server can call it before each question to notice changes."""
    base = Path(root)
    out = []
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base)
        if any(part.startswith(".") for part in rel.parts) or not p.is_file():
            continue
        if p.suffix.lower() in SUPPORTED or p.name == "collection.json":
            st = p.stat()
            out.append((rel.as_posix(), st.st_size, st.st_mtime_ns))
    return tuple(out)


def open_library(root: str) -> Library:
    folders = collection_folders(root)
    if not folders:
        raise ValueError(f"No readable documents (PDF, Word, EPUB, HTML, CSV, text and more; see src/formats.py) found in {root} or its sub-folders")
    indexes = {}
    for name, folder in folders.items():
        print(f"[library] collection {name}: {folder}", file=sys.stderr, flush=True)
        indexes[name] = rag.open_collection(str(folder), store_name=store_name(folder))
    return Library(indexes)
