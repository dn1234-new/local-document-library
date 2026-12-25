"""Chapter summaries and diagrams, written from the whole chapter, and kept so they are asked for once.

"Summarize the chapter on Nearby Friends" needs the whole chapter, not the few passages closest to
the question. So (src/topic.py decides when):

  1. The chapter's text, in page order, page headers left out, is cut into parts of PART_WORDS words.
  2. Notes: the model writes the main points of each part (one call per part).
  3. Summary: the model writes SUMMARY_SENTENCES sentences under short headings, in the chapter's
     order, from the numbered notes, citing them. Each sentence is checked against the parts its
     notes come from (rag.check_support, the same check as every answer); unsupported ones are left out.
  4. Diagram, when the question asks for one: one Mermaid diagram drawn from the same notes. It is
     shown as drawn by the model and not checked, since a diagram cannot be checked sentence by sentence.

Kept: each summary is saved under index_store/summaries/<folder>/ (deleted with its user, see
tenancy.forget_user) and keyed by the chapter's own text, so a changed document gets a new one.
Made ahead: after a library opens, schedule() queues the summaries of every chapter in its outlines;
one background thread writes them while no question is being answered (RAG_PRESUMMARIZE=0 turns
this off). Generic: any document with an outline (src/outline.py).
"""
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import outline
from config import STORE_DIR

VERSION = 1             # change when the prompts change, so old summaries are made again
PART_WORDS = 1800       # one notes call reads this much of the chapter
NOTES_PER_PART = 10
SUMMARY_SENTENCES = (12, 20)
PRESUMMARIZE = os.environ.get("RAG_PRESUMMARIZE", "1") != "0"
MAX_DIAGRAM_LINES = 80

NOTES_PROMPT = """Part {part} of the chapter "{title}" (pages {pages}):

{text}

{rule}
Write the main points of this part as up to {n} short, specific sentences, in the order the text
gives them: what is being built, its parts, how they work together, numbers, and trade-offs.
Use only this text. Reply with JSON only: {{"notes": ["<sentence>", ...]}}"""

SUMMARY_PROMPT = """Notes on the chapter "{title}" of {file}, numbered:

{notes}

{rule}
Write a summary of the chapter that someone new to the topic can follow{style}. Use {lo} to {hi}
sentences in plain words, grouped under 3 to 6 short headings that follow the chapter's order.
Use only the notes. After each sentence give the numbers of the notes it comes from.
Reply with JSON only: {{"sections": [{{"heading": "<heading>", "sentences": [{{"text": "<sentence>", "notes": [<numbers>]}}]}}]}}"""

DIAGRAM_PROMPT = """Notes about {title}:

{notes}

{rule}
Draw one Mermaid diagram that shows the main parts and how requests and data move between them,
using only these notes. Use "flowchart TD", at most 15 boxes, short labels in double quotes, no
HTML and no styling. Reply with the Mermaid code only."""

DIAGRAM_START = re.compile(r"^(flowchart|graph|sequenceDiagram)\b")

_key_locks: dict[str, threading.Lock] = {}
_key_locks_lock = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    """One writer per summary in this process (a question and the background job may want the same one)."""
    with _key_locks_lock:
        return _key_locks.setdefault(key, threading.Lock())


# ---------- the chapter's text ----------

def chapter_parts(index, file: str, first: int, last: int | None) -> list[dict]:
    """[{"text", "pages": (a, b)}] of the chapter, PART_WORDS words each. Pages are 1-based."""
    import rag
    headers = rag._page_headers(index, file)
    rows = [(int(c.metadata["page"]), i) for i, c in enumerate(index.chunks)
            if c.metadata.get("source_file") == file and str(c.metadata.get("page", "")).isdigit()
            and first - 1 <= int(c.metadata["page"]) <= (last - 1 if last else 10 ** 9)]
    parts, words, pages, seen = [], [], [], set()
    for page, i in sorted(rows):
        for line in index.chunks[i].page_content.splitlines():
            s = line.strip()
            if not s or s in seen or rag.is_header(s, headers):
                continue   # neighbouring chunks overlap; page headers say nothing
            seen.add(s)
            words += s.split()
            pages.append(page + 1)
            if len(words) >= PART_WORDS:
                parts.append({"text": " ".join(words), "pages": (pages[0], pages[-1])})
                words, pages = [], []
    if words:
        if parts and len(words) < PART_WORDS // 4:   # a short tail joins the part before
            parts[-1] = {"text": parts[-1]["text"] + " " + " ".join(words), "pages": (parts[-1]["pages"][0], pages[-1])}
        else:
            parts.append({"text": " ".join(words), "pages": (pages[0], pages[-1])})
    return parts


def _key(file: str, title: str, parts: list[dict]) -> str:
    raw = json.dumps([VERSION, file, title, [p["text"] for p in parts]], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def folder_dir(folder) -> Path:
    """Where the summaries of one document folder are kept."""
    full = str(Path(folder).resolve())
    return Path(STORE_DIR) / "summaries" / hashlib.sha256(full.encode("utf-8")).hexdigest()[:16]


def _store_path(index, file: str, key: str) -> Path | None:
    src = next((c.metadata.get("source") for c in index.chunks if c.metadata.get("source_file") == file), None)
    return folder_dir(Path(src).parent) / f"{key}.json" if src else None


def load(path: Path | None) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None
    except (OSError, ValueError):
        return None


def save(path: Path | None, record: dict) -> None:
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as err:
        print(f"[summary] could not save {path.name}: {err}", file=sys.stderr)


# ---------- writing ----------

def _notes(title: str, parts: list[dict]) -> list[dict]:
    """[{"text", "part"}] for every part (one model call each, side by side when Ollama allows)."""
    import rag
    import workers

    def one(n):
        p = parts[n]
        got = rag.parse(rag.ask(NOTES_PROMPT.format(part=n + 1, title=title, pages=f"{p['pages'][0]}-{p['pages'][1]}",
                                                    text=p["text"], rule=rag.DATA_RULE, n=NOTES_PER_PART), stage="write"))
        notes = got.get("notes") if isinstance(got, dict) else None
        return [{"text": str(t).strip(), "part": n} for t in (notes or [])[:NOTES_PER_PART] if str(t).strip()]
    return [note for found in workers.map_llm(one, range(len(parts))) for note in found]


def write_summary(index, file: str, item: dict, last: int | None, style: str = "") -> dict | None:
    """The chapter's summary record, from the store when it was made before. None when the chapter
    has no text or no sentence could be checked. Record: {"title", "file", "pages", "sections":
    [{"heading", "sentences": [{"text", "parts"}]}], "dropped", "parts": [{"pages"}], "notes"}."""
    import rag
    import tracer
    import workers
    parts = chapter_parts(index, file, item["page"], last)
    if not parts:
        return None
    key = _key(file, item["title"], parts)
    path = _store_path(index, file, key)
    with _lock_for(key):
        record = load(path)
        if record:
            return record
        return _write(index, file, item, last, style, parts, path)


def _write(index, file, item, last, style, parts, path) -> dict | None:
    import rag
    import tracer
    import workers
    import jobs
    with tracer.span("summary", title=item["title"], parts=len(parts)) as sp:
        jobs.report(f"reading {item['title']} ({len(parts)} parts) and taking notes")
        notes = _notes(item["title"], parts)
        sp["notes"] = len(notes)
        if not notes:
            return None
        listing = "\n".join(f"[{n + 1}] {x['text']}" for n, x in enumerate(notes))
        jobs.report(f"writing the summary of {item['title']} from {len(notes)} notes")
        got = rag.parse(rag.ask(SUMMARY_PROMPT.format(title=item["title"], file=file, notes=listing, rule=rag.DATA_RULE,
                                                      style=style, lo=SUMMARY_SENTENCES[0], hi=SUMMARY_SENTENCES[1]),
                                stage="write"))
        sections = got.get("sections") if isinstance(got, dict) else None
        todo = []   # [section n, text, parts]
        for s_n, sec in enumerate(sections if isinstance(sections, list) else []):
            for s in (sec.get("sentences") or []) if isinstance(sec, dict) else []:
                if not isinstance(s, dict) or not str(s.get("text", "")).strip():
                    continue
                cites = rag._cites(s.get("notes"), len(notes))
                todo.append([s_n, rag._CITE_MARK.sub("", str(s["text"])).strip(),
                             sorted({notes[c - 1]["part"] for c in cites})])
        todo = todo[:SUMMARY_SENTENCES[1] + 5]
        jobs.report(f"checking {len(todo)} sentences of the summary against the chapter")
        verdicts = workers.map_llm(
            lambda t: bool(t[2]) and rag.check_support(t[1], [(p + 1, parts[p]["text"]) for p in t[2]]), todo)
        kept_sections, dropped = [], 0
        for s_n, sec in enumerate(sections if isinstance(sections, list) else []):
            kept = [{"text": t[1], "parts": t[2]} for t, ok in zip(todo, verdicts) if t[0] == s_n and ok]
            dropped += sum(1 for t, ok in zip(todo, verdicts) if t[0] == s_n and not ok)
            if kept:
                kept_sections.append({"heading": str(sec.get("heading") or "").strip()[:80], "sentences": kept})
        sp["kept"], sp["dropped"] = sum(len(s["sentences"]) for s in kept_sections), dropped
    if not kept_sections:
        return None
    record = {"title": item["title"], "file": file, "pages": [item["page"], last or parts[-1]["pages"][1]],
              "sections": kept_sections, "dropped": dropped, "parts": [{"pages": p["pages"]} for p in parts],
              "notes": [x["text"] for x in notes], "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    save(path, record)
    return record


def diagram(title: str, notes: list[str]) -> str | None:
    """Mermaid code for the notes, or None when the model's reply is not a usable diagram."""
    import rag
    if not notes:
        return None
    import tracer
    import jobs
    jobs.report(f"drawing the diagram for {title}")
    listing = "\n".join(f"- {n}" for n in notes[:60])
    prompt = DIAGRAM_PROMPT.format(title=title, notes=listing, rule=rag.DATA_RULE)
    with tracer.span("diagram") as sp:
        for attempt in range(2):   # one more try when the reply is not usable Mermaid code
            reply = rag.ask(prompt if attempt == 0 else prompt + RETRY_NOTE, stage="write")
            code = clean_diagram(reply)
            sp[f"reply{attempt + 1}"] = str(reply)[:300]
            if code:
                sp["ok"] = True
                return code
        sp["ok"] = False
    return None


RETRY_NOTE = ('\nYour last reply could not be used. Reply with Mermaid code only: the first line must be '
              '"flowchart TD", then one arrow per line, such as A["Client"] --> B["Server"].')


def clean_diagram(reply: str) -> str | None:
    """The Mermaid code in a model's reply: a ```mermaid block, else the lines from the first
    "flowchart"/"graph" line on. None when there is none, or it is too long or has links."""
    raw = str(reply or "")
    block = re.search(r"```(?:mermaid)?[^\n]*\n(.*?)```", raw, re.S)
    text = block.group(1) if block else raw
    lines = [ln.rstrip() for ln in text.replace("<", " ").replace(">>", ">").splitlines() if ln.strip()]
    start = next((i for i, ln in enumerate(lines) if DIAGRAM_START.match(ln.strip())), None)
    if start is None:
        return None
    lines = lines[start:]
    if not block:   # prose after the code: stop at the first line that is not diagram syntax
        end = next((i for i, ln in enumerate(lines[1:], 1) if not re.search(r"-->|---|==>|-\.->|\[|\(|\{|^\s*(end|subgraph|direction)\b|:", ln)), len(lines))
        lines = lines[:end]
    if len(lines) < 2 or len(lines) > MAX_DIAGRAM_LINES:
        return None
    if any("```" in ln or re.search(r"\b(click|href|javascript)\b", ln, re.I) for ln in lines):
        return None   # no links or scripts from a model's reply
    return "\n".join(lines)


def with_diagram(index, file: str, item: dict, last: int | None, record: dict) -> str | None:
    """The record's diagram, drawn once and kept with the summary."""
    if record.get("diagram"):
        return record["diagram"]
    code = diagram(item["title"], record.get("notes") or [])
    if code:
        parts = chapter_parts(index, file, item["page"], last)
        record["diagram"] = code
        save(_store_path(index, file, _key(file, item["title"], parts)), record)
    return code


def render(record: dict, code: str | None = None, asked_diagram: bool = False) -> str:
    """The summary as Markdown (without the sources line)."""
    a, b = record["pages"]
    out = [f"**Summary of {record['title']}** ({record['file']}, pages {a}-{b})"]
    for sec in record["sections"]:
        out += ["", f"### {sec['heading']}" if sec["heading"] else "", " ".join(s["text"] for s in sec["sentences"])]
    if record.get("dropped"):
        out += ["", f"_{record['dropped']} sentence(s) left out because the chapter does not support them._"]
    if code:
        out += ["", "**Diagram** (drawn by the model from the chapter; not checked like the sentences above):", "",
                "```mermaid", code, "```"]
    elif asked_diagram:
        out += ["", "_I could not draw a usable diagram for this chapter._"]
    return "\n".join(x for x in out if x is not None)


def evidence_text(record: dict) -> str:
    """What "evidence" shows for a summary: which part of the chapter each sentence was checked against."""
    out = [f"Each sentence of the summary of **{record['title']}** was checked against these parts of {record['file']}:"]
    for sec in record["sections"]:
        for s in sec["sentences"]:
            pages = ", ".join(f"pages {record['parts'][p]['pages'][0]}-{record['parts'][p]['pages'][1]}" for p in s["parts"]
                              if p < len(record["parts"]))
            out.append(f"- {s['text']} ({pages})")
    return "\n".join(out)


# ---------- made ahead of time ----------

_libs: list = []                 # libraries waiting to be looked through
_seen_libs: set[int] = set()     # id() of libraries already queued (a new upload makes a new library)
_done: set[tuple] = set()        # chapters already written or tried in this process
_jobs_lock = threading.Lock()
_worker: threading.Thread | None = None
_busy = lambda: False   # noqa: E731  (the server sets it: True while a question is being answered)


def set_busy_check(fn) -> None:
    global _busy
    _busy = fn


def schedule(lib) -> bool:
    """Queue this library: a background thread writes the summary of every chapter in its outlines
    that has none yet, while no question is being answered. Returns True when newly queued.
    Costs nothing in the request: outlines are read in the background thread."""
    if not PRESUMMARIZE or lib is None:
        return False
    with _jobs_lock:
        if id(lib) in _seen_libs:
            return False
        _seen_libs.add(id(lib))
        _libs.append(lib)
    _start()
    return True


def _start() -> None:
    global _worker
    with _jobs_lock:
        if _worker is not None and _worker.is_alive():
            return
        _worker = threading.Thread(target=_run, name="presummarize", daemon=True)
        _worker.start()


SKIP_TITLES = re.compile(r"^\s*(?:(?:chapter|part)\s*\w{1,6}\b[\s:.\-]*)?(?:index|contents|table\s+of\s+contents|glossary|"
                         r"bibliography|references|acknowledg\w*|copyright|about\s+the\s+authors?|reminders|"
                         r"how\s+to\s+get\s+(?:tax\s+)?help)\s*$", re.I)


def chapters(lib) -> list[tuple]:
    """[(index, file, item, last page)] of every top-level outline entry in the library: the user's
    own documents first (the ones most likely to be asked about), back matter such as an index left out."""
    out = []
    indexes = getattr(lib, "indexes", {})
    order = sorted(indexes, key=lambda name: name != "my-documents")
    for index in (indexes[name] for name in order):
        for _, file in outline.files_in({"": index}):
            items = [it for it in outline.outline(index, file)["items"] if it.get("page")]
            top = [it for it in items if (it.get("level") or 1) == 1]
            for n, it in enumerate(top):
                last = next((later["page"] - 1 for later in top[n + 1:] if later["page"] > it["page"]), None)
                if not SKIP_TITLES.match(it["title"]):
                    out.append((index, file, it, last))
    return out


def _run() -> None:
    while True:
        with _jobs_lock:
            if not _libs:
                return
            lib = _libs.pop(0)
        try:
            todo = chapters(lib)
        except Exception as err:   # noqa: BLE001
            print(f"[summary] could not read outlines: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
            continue
        for index, file, item, last in todo:
            job = (file, item["title"], item["page"], last, len(index.chunks))
            if job in _done:
                continue
            _done.add(job)
            while _busy():   # questions first: wait until none is being answered
                time.sleep(2)
            try:
                t = time.perf_counter()
                write_summary(index, file, item, last)
                if time.perf_counter() - t > 1:
                    print(f"[summary] made ahead: {file}: {item['title']} ({time.perf_counter() - t:.0f} s)",
                          file=sys.stderr, flush=True)
            except Exception as err:   # noqa: BLE001  (Ollama down, odd text: tried again at the next start)
                print(f"[summary] {file}: {item['title']}: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
