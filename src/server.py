"""Chat server: speaks the OpenAI chat API so Open WebUI (or any OpenAI-compatible client)
can talk to the document search.

Run (from the project root, Ollama running):
    python src/server.py                 # http://127.0.0.1:8000/v1
    RAG_PORT=8001 RAG_DATA_DIR=/path python src/server.py

Documents: RAG_DATA_DIR, else collections/ if it exists (several collections, #6), else data/.
With several collections, /v1/models lists "document-search" (picks the collection for each
question) and "document-search/<name>" for each collection.

Endpoints: GET /v1/models, POST /v1/chat/completions (streaming and not).

Rules (same as the MCP server):
  - Listens on 127.0.0.1 only. Optional API key: set RAG_API_KEY and clients must send it
    (scripts/start.sh makes one per install and gives it to Open WebUI).
  - Web pages in your browser cannot use it: requests must name 127.0.0.1 or localhost as the
    host (stops DNS rebinding), browser requests from other sites are refused (Origin and
    Sec-Fetch-Site), and POST bodies must be JSON, which a page cannot send to another site
    without the browser asking this server first. RAG_ALLOWED_ORIGINS=url,url allows more origins.
  - Read-only, except skills that the user runs by name (/web-import saves web pages into a
    collection) and only after the user replies "yes". The data folder is fixed at start.
  - Answers are the document's own words with file and page.
  - The web is searched only when the user answers a "not found" reply with "search online",
    and the result is labelled "not verified".
Built on Starlette (installed together with the mcp package), so nothing new to install.
"""
import asyncio
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from starlette.applications import Starlette  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402
from starlette.middleware import Middleware  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402

import condense  # noqa: E402
import meter  # noqa: E402
import rag  # noqa: E402
import tracer  # noqa: E402
tracer.SOURCE = "chat"   # who asked, in logs/traces.jsonl
from config import AUTO_RELOAD  # noqa: E402
from library import documents_key, open_library  # noqa: E402
import cache  # noqa: E402
import fairqueue  # noqa: E402
import jobs  # noqa: E402
import summary  # noqa: E402
import tenancy  # noqa: E402

# Multi-user mode (src/tenancy.py, RAG_MULTIUSER=1): documents come from RAG_LIBRARY_DIR (common/ and
# users/<key>/) and every call must name its user; DATA_DIR is then the common folder.
MULTIUSER = tenancy.MULTIUSER
DATA_DIR = tenancy.common_dir() if MULTIUSER else Path(os.environ.get("RAG_DATA_DIR") or (ROOT / "collections" if (ROOT / "collections").is_dir()
                                                    else ROOT / "data")).resolve()
HOST, PORT = "127.0.0.1", int(os.environ.get("RAG_PORT", "8000"))
API_KEY = os.environ.get("RAG_API_KEY", "")
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
ALLOWED_ORIGINS = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"} | {
    o.strip().rstrip("/") for o in os.environ.get("RAG_ALLOWED_ORIGINS", "").split(",") if o.strip()}
MODEL_ID = "document-search"
LOG_FILE = ROOT / "logs" / "server_calls.jsonl"
OTHERS = 2
QUOTE_CHARS = 300

# Visible text the server puts at the start of its own replies, so the next message can be understood
# without keeping any state on the server.
NEED_DETAIL = "I need one detail to answer this."
OFFER_WEB = 'Reply "search online" if you want me to try the web (the result will be marked not verified).'
SEARCHING_FOR = "Searching for: "  # first line of a reply when the question was rewritten from the chat
WEB_WORDS = {"search online", "search the web", "search web", "yes search online"}
# Under an answer: its pages, and the quotes only when asked for ("evidence"). RAG_SHOW_EVIDENCE=1
# shows the quotes under every answer, as before. RAG_SHOW_TIME=0 leaves out the response time line.
SHOW_EVIDENCE = os.environ.get("RAG_SHOW_EVIDENCE", "0") == "1"
SHOW_TIME = os.environ.get("RAG_SHOW_TIME", "1") != "0"
SOURCES = "Sources: "
ASK_EVIDENCE = 'Reply **evidence** to see the quotes.'
EVIDENCE_WORDS = re.compile(r"^(?:show\s+(?:me\s+)?)?(?:the\s+)?(?:evidence|quotes?|sources|citations?|proof)(?:\s+please)?$")
TIMED = {"answered", "unsure", "clarify", "web"}   # replies that get the response time line

_library = None
_library_key = None   # documents_key() when _library was opened
_libraries = None     # multi-user mode: tenancy.Libraries
_who = threading.local()   # multi-user mode: the user of the question this thread is answering
_reload_lock = threading.Lock()
_queue = None   # fairqueue.FairQueue, created in lifespan
# Questions answered at once. Single-user: 1 (as before). Multi-user: Ollama's parallel slots.
QUEUE_PER_USER = int(os.environ.get("RAG_QUEUE_PER_USER", "3"))


def concurrent_slots() -> int:
    setting = os.environ.get("RAG_CONCURRENT", "").strip()
    if setting.isdigit() and int(setting) > 0:
        return int(setting)
    if not MULTIUSER:
        return 1
    import workers
    return workers.model_slots()

# Skills (/skills, /<skill>, src/skills.py). A step that writes files or goes online waits for a
# "yes"; the waiting step is kept here (in memory, for CONFIRM_MINUTES) under a code shown in the reply.
CONFIRM_MINUTES = 15
CONFIRM_TAG = re.compile(r"confirmation code ([0-9a-f]{6})")
YES_WORDS = {"yes", "y", "ok", "okay", "go ahead", "yes please", "sure"}
_pending: dict[str, tuple[float, object]] = {}   # code -> (time, action); multi-user: (time, action, user key)


# The watcher (a background thread, started with the server when AUTO_RELOAD is on) looks at the
# documents folder every WATCH_SECONDS. A file added, changed or removed is indexed straight away
# in the background; questions meanwhile are answered from the documents already indexed, with a
# note saying what is still being indexed. Progress goes to the server log (shown by start.sh).
WATCH_SECONDS = 2
_watching = False
_status: dict = {"indexing": None, "announce": None, "skipped": None}


def _changes(old: tuple | None, new: tuple) -> list[str]:
    """What differs between two documents_key() values, as short phrases."""
    before = {n: (s, m) for n, s, m in (old or ())}
    after = {n: (s, m) for n, s, m in new}
    out = [f"{n} (new)" for n in after if n not in before]
    out += [f"{n} (changed)" for n in after if n in before and before[n] != after[n]]
    out += [f"{n} (removed)" for n in before if n not in after]
    return out or ["collection settings"]


def _watch() -> None:
    global _library, _library_key
    failed = None
    skipped_seen = set(unsupported_files())
    while True:
        time.sleep(WATCH_SECONDS)
        try:
            skipped = set(unsupported_files())
            new_skipped = sorted(skipped - skipped_seen)
            skipped_seen = skipped
            if new_skipped:
                print(f"[watcher] not indexed (file type not supported): {', '.join(new_skipped)}",
                      file=sys.stderr, flush=True)
                _status["skipped"] = new_skipped
            key = documents_key(str(DATA_DIR))
            if _library is None or key == _library_key or key == failed:
                continue
            time.sleep(WATCH_SECONDS)   # a file still being copied keeps changing: wait until it settles
            if documents_key(str(DATA_DIR)) != key:
                continue
            what = _changes(_library_key, key)
            print(f"[watcher] noticed {', '.join(what)}: indexing now", file=sys.stderr, flush=True)
            _status["indexing"], started = what, time.time()
            lib = open_library(str(DATA_DIR))
            with _reload_lock:
                _library, _library_key = lib, key
            _status["announce"], failed = what, None
            print(f"[watcher] index updated in {time.time() - started:.0f} s: {', '.join(what)}",
                  file=sys.stderr, flush=True)
        except Exception as err:   # a broken file, Ollama down, ...: report once, try again when files change
            failed = key
            print(f"[watcher] could not index the change: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
        finally:
            _status["indexing"] = None


def start_watcher() -> None:
    global _watching
    if AUTO_RELOAD and not _watching:
        _watching = True
        threading.Thread(target=_watch, name="watcher", daemon=True).start()
        print(f"[watcher] watching {DATA_DIR} for new, changed or removed documents", file=sys.stderr, flush=True)


def status_note() -> str:
    """A line for the top of an answer: what is being indexed now, or what just became searchable."""
    skipped = ""
    if _status.get("skipped"):
        names, _status["skipped"] = _status["skipped"], None
        skipped = (f"_Not indexed: {', '.join(names)} (file type not supported; see the README for the types read)._\n\n")
    return skipped + _indexing_note()


def _indexing_note() -> str:
    import progress
    if _status["indexing"]:
        cur = progress.CURRENT
        how = f" ({cur['what'].lower()} {cur['done'] * 100 // max(cur['total'], 1)}% done)" if cur else ""
        return (f"_Indexing {', '.join(_status['indexing'])}{how}. This answer comes from the documents "
                f"indexed before it; ask again when indexing is done to include it._\n\n")
    if _status["announce"]:
        done, _status["announce"] = _status["announce"], None
        return f"_Index updated: {', '.join(done)}. This answer includes it._\n\n"
    return ""


_long_jobs = threading.BoundedSemaphore(int(os.environ.get("RAG_LONG_JOBS", "1")))


@contextmanager
def long_job():
    """Study guide builds and research runs take minutes of model time. At most RAG_LONG_JOBS run at
    once, and none starts while questions are waiting: questions come first (load shedding)."""
    if _queue is not None and _queue.waiting() > 0:
        raise RuntimeError("the server is busy answering questions; please try again in a few minutes")
    if not _long_jobs.acquire(blocking=False):
        raise RuntimeError("another study guide or research run is going; please try again in a few minutes")
    try:
        yield
    finally:
        _long_jobs.release()


def current_user():
    return getattr(_who, "user", None)


def get_library():
    """The open library; in multi-user mode, the library of the user being answered."""
    if MULTIUSER:
        global _libraries
        user = current_user()
        if user is None:
            raise PermissionError("no user for this question")
        if _libraries is None:
            _libraries = tenancy.Libraries()
        return _libraries.for_user(user)
    return _single_library()


def _single_library():
    """The open library. Without the watcher (AUTO_RELOAD on but the server started another way,
    as in tests), a document added, changed or removed since it was opened makes it open again
    first: only those files are read and embedded again."""
    global _library, _library_key
    with _reload_lock:
        key = documents_key(str(DATA_DIR)) if AUTO_RELOAD else None
        if _library is not None and AUTO_RELOAD and not _watching and key != _library_key:
            print("[server] documents changed: reading new or changed files", file=sys.stderr, flush=True)
            _library = None
        if _library is None:
            print(f"[server] loading documents from {DATA_DIR}", file=sys.stderr, flush=True)
            _library = open_library(str(DATA_DIR))
            _library_key = key if key is not None else documents_key(str(DATA_DIR))
        return _library


def model_ids() -> list[str]:
    if MULTIUSER:   # the list can be asked for without a user; only the common names are shown
        global _libraries
        if _libraries is None:
            _libraries = tenancy.Libraries()
        names = _libraries.common_names()
    else:
        names = get_library().names
    return [MODEL_ID] + ([f"{MODEL_ID}/{n}" for n in names] if len(names) > 1 else [])


def collection_of(model: str) -> str | None:
    """"document-search/investing" -> "investing"; "document-search" (or anything else) -> route."""
    prefix = MODEL_ID + "/"
    return model[len(prefix):] if model.startswith(prefix) else None


# ---------- reading the chat ----------

ATTACHED_FILES = re.compile(r"^\s*<attached_files>.*?</attached_files>\s*", re.S)


def text_of(message: dict) -> str:
    """A message's text. Open WebUI puts a list of the attached files (<attached_files>...) in front
    of the user's words; that list is not part of the question."""
    c = message.get("content", "")
    if isinstance(c, list):  # OpenAI "parts" format
        c = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ATTACHED_FILES.sub("", str(c or ""), count=1)


def is_background_task(text: str) -> str | None:
    """Open WebUI asks the model for chat titles, tags and follow-up suggestions with prompts that start
    with '### Task:'. Those must not trigger a document search. Returns the kind, or None."""
    if not text.lstrip().startswith("### Task:"):
        return None
    low = text.lower()
    for kind in ("title", "tags", "follow"):
        if kind in low[:400]:
            return kind
    return "other"


def background_reply(kind: str) -> str:
    return {"title": '{"title": "Document search"}', "tags": '{"tags": []}',
            "follow": '{"follow_ups": []}'}.get(kind, "")


def recover_question(prev_assistant: str, prev_user: str) -> str:
    """The question we answered last time: the rewritten one if our reply showed it, else what the user typed."""
    for line in prev_assistant.splitlines()[:4]:   # after a possible indexing note
        line = line.strip().strip("_")
        if line.startswith(SEARCHING_FOR):
            return line[len(SEARCHING_FOR):].strip()
    return prev_user


def interpret(messages: list[dict]) -> dict:
    """Decide what the last message means. Returns {"kind": ..., ...}:
       question (question, detail, prior_questions, last_answer) | web (question) | task (reply) | empty."""
    msgs = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not msgs or msgs[-1]["role"] != "user":
        return {"kind": "empty"}
    last = text_of(msgs[-1]).strip()
    task = is_background_task(last)
    if task:
        return {"kind": "task", "reply": background_reply(task)}
    prev_assistant = text_of(msgs[-2]).strip() if len(msgs) >= 2 and msgs[-2]["role"] == "assistant" else ""
    prev_user = text_of(msgs[-3]).strip() if len(msgs) >= 3 and msgs[-3]["role"] == "user" else ""
    if NEED_DETAIL in prev_assistant[:600] and prev_user:
        return {"kind": "question", "question": recover_question(prev_assistant, prev_user), "detail": last,
                "prior_questions": [], "last_answer": ""}
    if OFFER_WEB in prev_assistant and prev_user and last.lower().strip(" .!") in WEB_WORDS:
        earlier = [text_of(m).strip() for m in msgs[:-3] if m["role"] == "user"]
        return {"kind": "web", "question": recover_question(prev_assistant, prev_user),
                "prior_questions": [q for q in earlier if q and not is_background_task(q)]}
    earlier = [text_of(m).strip() for m in msgs[:-1] if m["role"] == "user"]
    earlier = [q for q in earlier if q and not is_background_task(q)]
    return {"kind": "question", "question": last, "detail": "", "prior_questions": earlier,
            "last_answer": prev_assistant}


# ---------- writing the reply ----------

def where(e: dict) -> str:
    if e.get("url"):   # a saved web page (src/webimport.py)
        return f"{e['file']} ({e['url']}, fetched {e.get('fetched')})"
    if e.get("where"):   # "chapter 3: ...", "slide 5", "rows 41-80" (src/formats.py)
        return f"{e['file']}, {e['where']}"
    return f"{e['file']}, page {e['page']}" if e.get("page") else e["file"]


def quote_block(text: str) -> str:
    return "\n".join("> " + line if line.strip() else ">" for line in text.strip().splitlines())


def diagram_lines(result: dict) -> list[str]:
    """A diagram the question asked for (src/summary.py draws it): marked as not checked."""
    code = result.get("diagram")
    if code is None:
        return []
    if not code:
        return ["", "_I could not draw a usable diagram for this._"]
    return ["", "**Diagram** (drawn by the model from the passages; not checked like the sentences above):", "",
            "```mermaid", code, "```"]


def pages_of(evidence: list[dict]) -> str:
    """'book.pdf, pages 44, 45; notes.md': the places the answer comes from, file by file."""
    by_file: dict[str, list[str]] = {}
    for e in evidence:
        spots = by_file.setdefault(e["file"], [])
        spot = e.get("where") or (str(e["page"]) if e.get("page") else None)
        if spot and spot not in spots:
            spots.append(spot)
    parts = []
    for f, spots in by_file.items():
        if not spots:
            parts.append(f)
        elif all(x.isdigit() for x in spots):
            nums = sorted(int(x) for x in spots)
            parts.append(f"{f}, page{'s' if len(nums) > 1 else ''} {', '.join(map(str, nums))}")
        else:
            parts.append(f"{f}, {'; '.join(spots)}")
    return "; ".join(parts) or "the documents"


def evidence_reply(result: dict) -> str | None:
    """What "evidence" shows after an answer whose quotes were left out, or None."""
    if SHOW_EVIDENCE or result.get("status") != "answered":
        return None
    if result.get("answer_mode") == "summary":
        return result.get("evidence_text")
    if result.get("answer_mode") != "write":
        return None
    ev = result.get("evidence") or []
    out = ["**Evidence** (copied word for word):"]
    out += [quote_block(f"{e['quote']}\n({where(e)})") + "\n" for e in ev if e.get("cited")]
    others = [e for e in ev if not e.get("cited")][:OTHERS]
    if others:
        out += ["", "Other close passages:"] + [f"- ({where(e)}) {e['quote'][:QUOTE_CHARS]}" for e in others]
    return "\n".join(out)


def _evidence_scope() -> str:
    user = current_user() if MULTIUSER else None
    return user.key if user else "local"


def remember_evidence(reply: str, evidence: str | None) -> None:
    if evidence:
        cache.put_evidence(_evidence_scope(), reply.split("_" + SOURCES)[0], evidence)


def recall_evidence(messages: list[dict]) -> str:
    prev = next((text_of(m) for m in reversed(messages[:-1]) if m.get("role") == "assistant"), "")
    if "_" + SOURCES not in prev:
        return "The last answer has no quotes left out: what it is based on is shown with it."
    found = cache.get_evidence(_evidence_scope(), prev.replace("&lt;", "<").split("_" + SOURCES)[0]) if prev else None
    if found:
        return found
    return ("I no longer have the quotes for that answer (they are kept for a day). "
            "Ask the question again, then reply **evidence**.")


def format_result(result: dict) -> str:
    text = _format_result(result)
    flagged = result.get("flagged") or []
    if flagged:
        text += ("\n\n**Warning:** " + (f"{len(flagged)} passages" if len(flagged) > 1 else "a passage") +
                 " found for this question speak to an AI instead of the reader (possible prompt injection) "
                 "and were not used:\n" + "\n".join(f"- ({where(e)}) {e['quote'][:QUOTE_CHARS]}" for e in flagged))
    return text


def _format_result(result: dict) -> str:
    if result.get("answer_mode") == "outline":   # a whole-document question (src/outline.py)
        return result["answer"]
    ev = result.get("evidence") or []
    status = result["status"]
    if status == "answered" and result.get("answer_mode") == "summary":   # a chapter summary (src/summary.py)
        if SHOW_EVIDENCE:
            return result["answer"] + "\n\n" + result["evidence_text"]
        return result["answer"] + f"\n\n_{SOURCES}{result['sources']}. Reply **evidence** to see what each sentence was checked against._"
    if status == "answered" and result.get("answer_mode") == "write" and not SHOW_EVIDENCE:
        cited = [e for e in ev if e.get("cited")]
        out = [result["answer"].strip()]
        dropped = (result.get("written") or {}).get("dropped") or []
        if dropped:
            out += ["", f"_{len(dropped)} sentence(s) left out because the passages do not support them._"]
        if result.get("polarity_differs"):
            out += ["", "**Note:** some close passages say NOT or no. Reply **evidence** and read them before relying on this answer."]
        out += diagram_lines(result)
        out += ["", f"_{SOURCES}{pages_of(cited or ev[:1])}. {ASK_EVIDENCE}_"]
        return "\n".join(out)
    if status == "answered" and result.get("answer_mode") == "write":
        cited = [e for e in ev if e.get("cited")]
        out = [result["answer"].strip()] + diagram_lines(result) + ["", "**Evidence** (copied word for word):"]
        out += [quote_block(f"{e['quote']}\n({where(e)})") + "\n" for e in cited]
        dropped = (result.get("written") or {}).get("dropped") or []
        if dropped:
            out += [f"_{len(dropped)} sentence(s) left out because the passages do not support them._"]
        if result.get("polarity_differs"):
            out += ["", "**Note:** some close passages say NOT or no. Please read them before relying on this answer."]
        others = [e for e in ev if not e.get("cited")][:OTHERS]
        if others:
            out += ["", "Other close passages:"]
            out += [f"- ({where(e)}) {e['quote'][:QUOTE_CHARS]}" for e in others]
        return "\n".join(out)
    if status == "answered":
        out = [quote_block(result["answer"]), "", f"**Source:** {where(ev[0])}"]
        if result.get("polarity_differs"):
            out += ["", "**Note:** some close passages say NOT or no. Please read them before relying on this answer."]
        others = ev[1:1 + OTHERS]
        if others:
            out += ["", "Other close passages:"]
            out += [f"- ({where(e)}) {e['quote'][:QUOTE_CHARS]}" for e in others]
        return "\n".join(out)
    if status == "clarify":
        out = [NEED_DETAIL, "", f"**{result['clarifying_question']}**", "", "The documents give different answers:"]
        out += [f"- ({where(e)}) {e['quote'][:QUOTE_CHARS]}" for e in ev]
        return "\n".join(out)
    out = ["I could not find an answer to this in the documents."]
    if ev:
        out += ["", "Closest passages (these do not answer the question):"]
        out += [f"- ({where(e)}) {e['quote'][:QUOTE_CHARS]}" for e in ev]
    out += ["", OFFER_WEB]
    return "\n".join(out)


def about_near(question: str) -> str:
    """Context for the web query: the "about" lines of the files closest to the question."""
    index = get_library().index_for(question)
    return index.about_for(index.retrieve(question))


def web_answer(question: str, prior_questions: list[str]) -> str:
    try:
        import websearch
    except ImportError as err:
        return f"Web search is not available here ({err})."
    query = websearch.web_query(question, prior_questions, about_near(question), rag.ask, rag.parse)
    head = [f"_Searched the web for: {query}_", ""]
    pages = websearch.search_web(query)
    if not pages:
        reason = websearch.last_error
        return "\n".join(head + [f"The web search failed: {reason}" if reason else "The web search found no pages."])
    out = head + ["**Not verified:** this summary was written by the model from web pages, not from your documents.", "",
                  websearch.summarize(question, pages), "", "Sources:"]
    out += [f"{i}. {p['title']} - {p['url']}" for i, p in enumerate(pages, 1)]
    return "\n".join(out)


def _skill_reply(reply) -> str:
    """Text of a skills.Reply for the chat; a confirmation is parked under a short code."""
    global _library
    if reply.reload:
        _library = None   # new or changed documents are read at the next question
    if not reply.confirm:
        return reply.text
    now = time.time()
    for code in [c for c, v in _pending.items() if now - v[0] > CONFIRM_MINUTES * 60]:
        del _pending[code]
    code = secrets.token_hex(3)
    question, action = reply.confirm
    user = current_user()
    _pending[code] = (now, action, user.key if user else None)
    return (f"{reply.text}\n\n**{question}** Reply **yes** to go ahead, or anything else to cancel. "
            f"_(confirmation code {code})_")


def skill_turn(messages: list[dict], collection: str | None) -> str | None:
    """The reply when the last message is a skill command or answers a skill's confirmation, else None."""
    import skills
    msgs = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not msgs or msgs[-1]["role"] != "user":
        return None
    last = text_of(msgs[-1]).strip()
    if last.startswith("!"):   # in case the chat window keeps "/" for its own commands
        last = "/" + last[1:]
    ctx = skills.Context(get_library=get_library, collection=collection, progress=jobs.report)
    if MULTIUSER:
        user = current_user()
        ctx = skills.Context(get_library=get_library, collection=tenancy.PRIVATE,
                             folder_for=lambda name: tenancy.folder_for(user, name),
                             check_item=lambda item: tenancy.check_item(user, item),
                             read_folder=lambda name: tenancy.read_folder(user, name),
                             study_dir=lambda folder: tenancy.study_dir(user, folder),
                             may_build=lambda folder: tenancy.may_build(user, folder),
                             research_dir=tenancy.RESEARCH_DIR / "users" / user.key,
                             long_job=long_job, paths=False, progress=jobs.report)
        name = last.split()[0][1:].lower() if skills.is_command(last) else None
        if name is not None and name not in tenancy.ALLOWED_COMMANDS:
            return (f"/{name} is not available when several people share this library yet. "
                    f"Available: /library (your own documents: /library add <web address>), /ask-documents.")
    if skills.is_command(last):
        return _skill_reply(skills.handle(last, ctx))
    prev = text_of(msgs[-2]) if len(msgs) >= 2 and msgs[-2]["role"] == "assistant" else ""
    m = CONFIRM_TAG.search(prev[-200:])
    if not m:
        return None
    waiting = _pending.get(m.group(1))
    user = current_user()
    if waiting is not None and waiting[2] != (user.key if user else None):
        waiting = None   # someone else's confirmation: not theirs to run
    else:
        _pending.pop(m.group(1), None)
    word = last.lower().strip(" .!")
    if word not in YES_WORDS:   # "no" cancels; anything else is a new message and cancels too
        return "Cancelled. Nothing was changed." if word in ("no", "n", "cancel", "stop") else None
    if waiting is None:
        return "That confirmation has expired (or the server restarted). Please type the command again."
    return _skill_reply(waiting[1]())


# Plain-language requests about the library itself, answered without searching the documents.
_WORDS = r"(documents|document|files|docs|pdfs|sources)"
_PLACE = r"(the )?(system|library|index|data( folder)?|collection)"
LIST_DOCS = re.compile(
    rf"^(please )?(list|show)( me)?( all)?( the| my| your)? {_WORDS}( in {_PLACE})?$"
    rf"|^(what|which) {_WORDS} (do you have|are (there|indexed|loaded|available|searchable)|(are )?in {_PLACE})$"
    rf"|^what are (the|your|my) {_WORDS}( in {_PLACE}| you have)?$"
    rf"|^what (do you|can you) (know|search)( about)?$")
REINDEX = re.compile(
    rf"^(please )?(re-?index|rescan|re-?scan|reload|refresh|rebuild)( the)?( index| {_WORDS}| library| data)?"
    rf"( in (the )?data( folder)?)?( now)?$")


def _plain(text: str) -> str:
    """Lower case, no markdown or punctuation, single spaces: for matching commands and comparing questions."""
    return " ".join(re.sub(r"[^a-z0-9' -]", " ", text.lower().replace("*", "").replace("_", " ")).split())


def unsupported_files() -> list[str]:
    """Files in the documents folder that are not read (type not supported), hidden ones aside."""
    from loader import SUPPORTED
    out = []
    for p in sorted(DATA_DIR.rglob("*")):
        rel = p.relative_to(DATA_DIR)
        if p.is_file() and not any(x.startswith(".") for x in rel.parts) and p.suffix.lower() not in SUPPORTED \
                and p.name != "collection.json" and rel.parts[0] != "removed":
            out.append(rel.as_posix())
    return out


def library_reply(kind: str) -> str:
    lib = get_library()
    lines = []
    if kind == "reindex":
        lines.append("Documents are indexed automatically: the folder is checked every few seconds, and a new, "
                     "changed or removed file is indexed straight away (progress shows in the terminal that "
                     "runs scripts/start.sh).")
        if _status["indexing"]:
            lines.append(f"Indexing now: {', '.join(_status['indexing'])}.")
        lines.append("")
    total = 0
    for name, index in lib.indexes.items():
        files = Counter(Path(c.metadata.get("source_file", "?")).name for c in index.chunks)
        total += len(files)
        head = f"**{name}**" + (f" ({index.about})" if getattr(index, "about", "") else "")
        lines.append(head if len(lib.indexes) > 1 else "Searchable documents:")
        lines += [f"- {f}" for f in sorted(files)]
    skipped = unsupported_files()
    if skipped:
        lines += ["", "Not searchable (file type not supported; see the README for the types read):"]
        lines += [f"- {f}" for f in skipped]
    return "\n".join(lines).strip() + f"\n\n_{total} searchable file(s). Folder: {DATA_DIR.name}/_"


def respond(messages: list[dict], collection: str | None = None, user=None) -> tuple[str, dict]:
    """The whole reply text for these messages, plus {tokens, status} for the log. Blocking.
    Document and model text can carry Markdown images, links or HTML (a planted image makes the
    chat window fetch an outside address), so the reply goes out with them as plain characters.
    user: the tenancy.User asking (multi-user mode only)."""
    _who.user = user
    try:
        if user is not None:
            tracer.preset(user=user.key)   # traces name the user by key, never by id or email
        last = next((text_of(m) for m in reversed(messages) if m.get("role") == "user"), "")
        task = is_background_task(last)
        busy = None if task or user is None else tenancy.indexing_status(tenancy.user_dir(user))
        if busy:   # the user's new file is not searchable yet: say so now instead of a long silent wait
            return rag.inert_markdown(still_reading(busy)), {"status": "indexing", "tokens": 0}
        note = "" if task else upload_note(user)   # not into a chat-title request
        pending = None if task or user is None or _libraries is None else _libraries.common_pending()
        if pending:
            note += (f"_Re-reading changed common documents ({', '.join(pending[:5])}). This answer comes from "
                     f"the version read before; ask again in a few minutes to include the change._\n\n")
        text, info = _respond(messages, collection)
        text = note + text
    finally:
        _who.user = None
        tracer.discard_preset()
    return rag.inert_markdown(text), info


def still_reading(st: dict) -> str:
    """The reply while a user's new files are being read (tenancy.indexing_status)."""
    names = ", ".join(st.get("files") or []) or "your new document"
    mins = int((time.time() - (st.get("since") or time.time())) // 60)
    since = "just now" if mins < 1 else f"{mins} min ago"
    step = f" Now {st['step']}." if st.get("step") else ""
    return (f"_Still reading **{names}** (started {since}).{step} A large or scanned book can take "
            f"10 minutes or more. Please wait, then ask your question again: the answer will include it._")


def _respond(messages: list[dict], collection: str | None = None) -> tuple[str, dict]:
    skill_text = skill_turn(messages, collection)
    if skill_text is not None:
        return skill_text, {"status": "skill", "tokens": 0}
    last_user = next((text_of(m) for m in reversed(messages) if m.get("role") == "user"), "")
    plain = _plain(last_user)
    if len(plain.split()) <= 10 and (LIST_DOCS.match(plain) or REINDEX.match(plain)):
        return library_reply("list" if LIST_DOCS.match(plain) else "reindex"), {"status": "library", "tokens": 0}
    if EVIDENCE_WORDS.match(plain.lower()) and any(m.get("role") == "assistant" for m in messages):
        return recall_evidence(messages), {"status": "evidence", "tokens": 0}
    action = interpret(messages)
    kind = action["kind"]
    if kind == "task":
        return action["reply"], {"status": "task", "tokens": 0}
    if kind == "empty":
        return "Ask me a question about your documents.", {"status": "empty", "tokens": 0}
    if kind == "web":
        meter.reset()
        text = web_answer(action["question"], action["prior_questions"])
        return text, {"status": "web", "tokens": meter.snapshot()["total"] or 0}
    question, shown, condense_tokens = action["question"], status_note(), 0
    if not action["detail"]:
        meter.reset()
        t = time.perf_counter()
        question = condense.condense(action["prior_questions"], action["last_answer"], action["question"],
                                     rag.ask, rag.parse)
        condense_tokens = meter.snapshot()["total"] or 0
        if _plain(question) != _plain(action["question"]):   # not for case, markdown or punctuation only
            shown += f"_{SEARCHING_FOR}{question}_\n\n"
        tracer.preset(typed_question=action["question"], condensed=question != action["question"],
                      condense_ms=round((time.perf_counter() - t) * 1000, 1), condense_tokens=condense_tokens)
    lib = get_library()
    if not lib.indexes:
        return ("There are no documents to search yet. Add a web page to your own documents with "
                "/library add <web address>, or ask an admin to add documents to the common library."), \
            {"status": "empty_library", "tokens": 0}
    summary.schedule(lib)   # chapter summaries made ahead, in the background (src/summary.py)
    key = _answer_key(question, collection) if not action["detail"] else None
    hit = cache.get_answer(key) if key else None
    if hit:
        tracer.discard_preset()   # no trace for a cached answer
        remember_evidence(hit["text"], hit.get("evidence"))
        return shown + hit["text"], {"status": "answered", "tokens": condense_tokens, "cached": True,
                                     "condense_tokens": condense_tokens, "collection": hit.get("collection"),
                                     "quotes": hit.get("quotes") or []}
    result = lib.answer(question, extra_context=action["detail"] or None, collection=collection)
    text, evidence = format_result(result), evidence_reply(result)
    remember_evidence(text, evidence)
    quotes = quotes_of(result)
    if key and result.get("status") == "answered":
        cache.put_answer(key, {"text": text, "evidence": evidence, "collection": result.get("collection"),
                               "quotes": quotes})
    tokens = result.get("tokens") or {}
    return shown + text, {
        "status": result["status"], "tokens": (tokens.get("total") or 0) + condense_tokens,
        "input": tokens.get("input") or 0, "output": tokens.get("output") or 0,
        "condensed": bool(shown), "condense_tokens": condense_tokens, "collection": result.get("collection"),
        "trace_id": result.get("trace_id"), "quotes": quotes}


def quotes_of(result: dict) -> list[dict]:
    """The quotes an answer rests on, as data (for agents asking over A2A, src/a2a_agent.py)."""
    import research
    return [{"quote": str(e.get("quote") or ""), "file": e.get("file"), "page": e.get("page"), "where": e.get("where")}
            for e in research._quotes_of(result) if e.get("quote")]


def _answer_key(question: str, collection: str | None) -> str | None:
    """The answer-cache key for this question (see src/cache.py), or None when saved answers must not
    be used. Reads go to saved answers first, unless a document changed on disk and is not indexed
    yet: then no saved answer is served and none is saved, since it would describe the old version.
    Multi-user: the versions come from the files on disk, and a changed file is read before answering."""
    if not MULTIUSER:
        if _library_key is None or (AUTO_RELOAD and documents_key(str(DATA_DIR)) != _library_key):
            return None   # being re-read (the watcher's note says so above the answer)
        from config import CHAT_MODEL, EMBED_MODEL, GRADE_MODEL
        version = hashlib.sha1(repr((_library_key, CHAT_MODEL, EMBED_MODEL, GRADE_MODEL)).encode()).hexdigest()[:16]
        return cache.answer_key(question, collection, f"single:{version}")
    if _libraries is None or _libraries.common_pending():
        return None   # common documents being re-read: their saved answers are about the old version
    user = current_user()
    return cache.answer_key(question, collection, _libraries.common_version(),
                            user.key, _libraries.private_version(user))


# ---------- uploads (multi-user phase 2b) ----------

UPLOAD_MAX_MB = int(os.environ.get("RAG_UPLOAD_MAX_MB", "150"))      # one file
USER_MAX_MB = int(os.environ.get("RAG_USER_MAX_MB", "500"))         # all of one user's documents
_recent_uploads: dict[str, list[str]] = {}   # user key -> files added since their last reply


def upload_note(user) -> str:
    """A line for the top of the next reply: files this user just added."""
    names = _recent_uploads.pop(user.key, None) if user is not None else None
    return f"_Added to your documents: {', '.join(names)}. This answer searches them too._\n\n" if names else ""


def save_upload(user, filename: str, data: bytes) -> str:
    """Put an uploaded file into the user's own documents (recorded, so /library undo removes it).
    Returns the name it was saved under. ValueError with the reason when refused."""
    import hashlib
    import tempfile
    import sources
    from loader import SUPPORTED
    name = re.sub(r"[^\w.-]+", "_", Path(filename or "").name).strip("._") or "document"
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"{filename}: only {', '.join(sorted(SUPPORTED))} files can be searched")
    if len(data) > UPLOAD_MAX_MB * 1024 * 1024:
        raise ValueError(f"{filename} is larger than {UPLOAD_MAX_MB} MB")
    folder = tenancy.user_dir(user, create=True)
    used = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    if used + len(data) > USER_MAX_MB * 1024 * 1024:
        raise ValueError(f"your documents would pass {USER_MAX_MB} MB; remove some with /library remove")
    digest = hashlib.sha256(data).hexdigest()
    stem, n = Path(name).stem, 1
    while (folder / name).exists():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest:
            return name   # the same file again (Open WebUI sends a chat's files with later messages too)
        n += 1
        name = f"{stem}-{n}{suffix}"
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / name
        staged.write_bytes(data)
        report = sources.add_files(folder, [str(staged)])
    if not any(line.startswith("added") for line in report):
        raise ValueError("; ".join(report))
    _recent_uploads.setdefault(user.key, []).append(name)
    return name


async def upload(request: Request):
    """POST /v1/library/upload {"filename", "content": base64}: called by the Open WebUI filter
    (scripts/openwebui_upload_filter.py) for each file attached in the chat, with the user's headers."""
    import base64
    if unauthorized(request):
        return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
    if not MULTIUSER:
        return JSONResponse({"error": {"message": "uploads are for multi-user mode; copy files into the "
                                       "documents folder instead"}}, status_code=404)
    user = tenancy.user_from_headers({k.lower(): v for k, v in request.headers.items()})
    if user is None:
        return JSONResponse({"error": {"message": "no user"}}, status_code=403)
    if int(request.headers.get("content-length") or 0) > (UPLOAD_MAX_MB * 1024 * 1024) * 4 // 3 + 4096:
        return JSONResponse({"error": {"message": f"larger than {UPLOAD_MAX_MB} MB"}}, status_code=413)
    try:
        body = await request.json()
        data = base64.b64decode(body["content"], validate=True)
        name = await run_in_threadpool(save_upload, user, str(body.get("filename") or ""), data)
    except ValueError as err:
        return JSONResponse({"error": {"message": str(err)}}, status_code=400)
    except Exception:
        return JSONResponse({"error": {"message": "body must be JSON with filename and base64 content"}},
                            status_code=400)
    how = tenancy.request_index(tenancy.user_dir(user), [name])   # read it now, not at the next question
    print(f"[server] upload: {name} for user {user.key} (indexing: {how})", file=sys.stderr, flush=True)
    return JSONResponse({"saved": name})


UPLOAD_MARK = "[Local Document Library]"   # starts the text Open WebUI keeps for a file we took


async def process(request: Request):
    """PUT /v1/library/process: Open WebUI's "external document loader" (start.sh points
    CONTENT_EXTRACTION_ENGINE=external here in multi-user mode). Open WebUI sends each file the
    moment it is attached, raw, with the sender's signed identity and our API key. The file goes
    into the sender's own documents and indexing starts at once; Open WebUI gets back one short
    line instead of the file's text, so it never reads or embeds the file itself."""
    from urllib.parse import unquote
    if unauthorized(request):
        return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
    if not MULTIUSER:
        return JSONResponse({"error": {"message": "uploads are for multi-user mode"}}, status_code=404)
    user = tenancy.user_from_headers({k.lower(): v for k, v in request.headers.items()})
    if user is None:
        return JSONResponse({"error": {"message": "no user"}}, status_code=403)
    filename = re.sub(r"^[0-9a-fA-F-]{36}_", "", unquote(request.headers.get("x-filename", "")))
    if int(request.headers.get("content-length") or 0) > UPLOAD_MAX_MB * 1024 * 1024:
        return JSONResponse({"error": {"message": f"{filename} is larger than {UPLOAD_MAX_MB} MB"}}, status_code=413)
    data = await request.body()
    try:
        name = await run_in_threadpool(save_upload, user, filename, data)
    except ValueError as err:
        return JSONResponse({"error": {"message": str(err)}}, status_code=400)
    how = tenancy.request_index(tenancy.user_dir(user), [name])
    print(f"[server] upload: {name} for user {user.key} (indexing: {how})", file=sys.stderr, flush=True)
    return JSONResponse({"page_content": f"{UPLOAD_MARK} {name} was added to your own documents. "
                                         "Questions search it once it is read.",
                         "metadata": {"source": name}})


async def forget_user(request: Request):
    """POST /v1/library/forget-user: a user was deleted in Open WebUI (scripts/openwebui_user_events.py).
    {"user_id": id}: permanently delete that user's documents, index, study guides, research runs and
    cached answers. {"keep_user_ids": [...], "total": n}: the start-up check (scripts/webui_functions.py)
    with every user Open WebUI has; folders of anyone else are deleted. Only with the API key."""
    if unauthorized(request):
        return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
    if not MULTIUSER:
        return JSONResponse({"error": {"message": "multi-user mode only"}}, status_code=404)
    try:
        body = await request.json()
        if "user_id" in body:
            keys = [tenancy.User(str(body["user_id"])).key]
        else:
            keep = [str(i) for i in body["keep_user_ids"]]
            if not keep or len(keep) != int(body["total"]):
                return JSONResponse({"error": {"message": "incomplete user list: nothing deleted"}}, status_code=400)
            known = {tenancy.User(i).key for i in keep}
            keys = [k for k in tenancy.user_keys() if k not in known]
    except (KeyError, TypeError, ValueError):
        return JSONResponse({"error": {"message": "body must be {\"user_id\"} or {\"keep_user_ids\", \"total\"}"}},
                            status_code=400)
    deleted = {}
    for key in keys:
        if _libraries is not None:
            _libraries.forget(key)
        _recent_uploads.pop(key, None)
        for cid in [c for c, v in _pending.items() if len(v) > 2 and v[2] == key]:
            _pending.pop(cid, None)
        gone = await run_in_threadpool(tenancy.forget_user, key)
        if gone:
            deleted[key] = gone
            print(f"[server] deleted user {key}: {', '.join(gone)}", file=sys.stderr, flush=True)
    return JSONResponse({"deleted": deleted})


# ---------- HTTP ----------

def refused(method: str, headers: dict[str, str]) -> tuple[int, str] | None:
    """Why a request is refused (status, message), or None. headers: lower-case names."""
    host = headers.get("host", "")
    name = host[1:host.find("]")] if host.startswith("[") else host.rsplit(":", 1)[0]
    if name.lower() not in LOCAL_HOSTS:
        return 421, "this server only answers requests addressed to 127.0.0.1 or localhost"
    origin = headers.get("origin")
    if origin is not None and origin.rstrip("/") not in ALLOWED_ORIGINS:
        return 403, "requests from other web sites are not allowed"
    if headers.get("sec-fetch-site", "") == "cross-site":
        return 403, "requests from other web sites are not allowed"
    if method == "POST" and not headers.get("content-type", "").lower().startswith("application/json"):
        return 415, "the body must be JSON (Content-Type: application/json)"
    return None


class LocalOnly:
    """ASGI middleware: refuse() every HTTP request before any route runs."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            why = refused(scope["method"], headers)
            if why:
                print(f"[server] refused {scope['method']} {scope['path']}: {why[1]}", file=sys.stderr, flush=True)
                return await JSONResponse({"error": {"message": why[1]}}, status_code=why[0])(scope, receive, send)
        await self.app(scope, receive, send)


def unauthorized(request: Request) -> bool:
    return bool(API_KEY) and request.headers.get("authorization", "") != f"Bearer {API_KEY}"


def log(entry: dict) -> None:
    try:
        LOG_FILE.parent.mkdir(exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as err:
        print(f"[server] could not write call log: {err}", file=sys.stderr)


async def models(request: Request):
    if unauthorized(request):
        return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
    return JSONResponse({"object": "list", "data": [
        {"id": m, "object": "model", "created": 0, "owned_by": "local"} for m in model_ids()]})


async def home(request: Request):
    """So opening the address in a browser shows that the server is up (the real endpoints are below it)."""
    return JSONResponse({"status": "ok", "model": MODEL_ID,
                         "endpoints": ["GET /v1/models", "POST /v1/chat/completions"],
                         "hint": "scripts/start.sh connects Open WebUI to this server"})


def chunk(cid: str, created: int, model: str, delta: dict, finish: str | None = None) -> str:
    body = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


async def chat(request: Request):
    if unauthorized(request):
        return JSONResponse({"error": {"message": "invalid API key"}}, status_code=401)
    try:
        body = await request.json()
        messages = body["messages"]
        assert isinstance(messages, list)
    except Exception:
        return JSONResponse({"error": {"message": "body must be JSON with a 'messages' list"}}, status_code=400)
    stream = bool(body.get("stream"))
    model = body.get("model") or MODEL_ID
    user = None
    if MULTIUSER:
        user = tenancy.user_from_headers({k.lower(): v for k, v in request.headers.items()})
        if user is None:
            return JSONResponse({"error": {"message": "no user: start Open WebUI with "
                                           "ENABLE_FORWARD_USER_INFO_HEADERS=True"}}, status_code=403)
        if not cache.allow(user.key):
            return JSONResponse({"error": {"message": "too many questions this minute; please wait a moment"}},
                                status_code=429)
    cid, created, started = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), time.time()
    who = user.key if user else "local"
    last = next((text_of(m) for m in reversed(messages) if m.get("role") == "user"), "")

    scope = collection_of(model)
    key = jobs.job_key(who, scope, messages, text_of)

    async def begin() -> tuple[dict | None, str | None, float]:
        """The job for this question: one already running or done for the same chat messages (asked
        again, also after the chat was closed), else a new one, started after a turn in the fair queue.
        Returns (job, refusal text, seconds waited for a turn)."""
        job = jobs.find(key)
        if job is not None:
            return job, None, 0.0
        try:
            await _queue.acquire(who)
        except fairqueue.QueueFull as err:
            return None, f"Please wait: {err}. Ask again when one is answered.", 0.0
        waited = round(time.time() - started, 2)
        loop = asyncio.get_running_loop()

        def work():
            try:
                return respond(messages, scope, user)
            finally:   # the turn ends when the work does, even if the asker went away
                loop.call_soon_threadsafe(_queue.release)
        try:
            return jobs.start(key, work), None, waited
        except Exception:
            _queue.release()
            raise

    def finish(job: dict, waited: float, reused: bool) -> tuple[str, dict]:
        text, info = job["text"], dict(job.get("info") or {})
        if job["status"] == "failed":
            print(f"[server] error: {text}", file=sys.stderr)
        seconds = round(time.time() - started, 2)
        if not reused:
            log({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "question": last[:200], **info,
                 **({"user": user.key} if user else {}), "waited": waited, "seconds": seconds})
        if SHOW_TIME and info.get("status") in TIMED:
            text += "\n\n" + time_line(seconds, waited, info.get("cached") or reused)
        return text, info

    async def wait_for(job: dict, limit: float | None = None):
        """Yields progress lines while the job runs, then the finished job (or None after limit seconds)."""
        t0, last_line, shown = time.time(), 0.0, ""
        while True:
            now = jobs.get(key) or job
            if now["status"] in ("done", "failed"):
                yield now
                return
            if now["status"] == "gone":
                yield {**now, "status": "failed", "info": {"status": "error", "tokens": 0},
                       "text": "The work on this question stopped (the server restarted?). Please ask again."}
                return
            busy = time.time() - t0
            if limit is not None and busy >= limit:
                yield None
                return
            line = jobs.current_progress(now)
            if busy >= FIRST_PROGRESS and (last_line == 0 or time.time() - last_line >= PROGRESS_EVERY
                                           and (line != shown or time.time() - last_line >= 2 * PROGRESS_EVERY)):
                note = "" if last_line else " You can close this chat: ask the same question here later to get the result."
                yield f"_Still working ({_took(time.time() - started)}){': ' + line if line else ''}.{note}_"
                last_line, shown = time.time(), line
            await asyncio.sleep(0.05 if busy < 3 else 0.5)   # quick replies are not held back

    if not stream:
        job, refused, waited = await begin()
        if refused:
            text, info = refused, {"status": "queue_full", "tokens": 0}
        else:
            reused = job["status"] == "done"
            done = None
            async for item in wait_for(job, limit=NONSTREAM_WAIT):
                if not isinstance(item, str):
                    done = item
            if done is None:
                text, info = (f"_Still working on this ({jobs.current_progress(jobs.get(key) or job) or 'started'}). "
                              "Ask the same question again in a minute to get the result._"), {"status": "working", "tokens": 0}
            else:
                text, info = finish(done, waited, reused)
        return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": model,
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                          "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": info.get("input", 0), "completion_tokens": info.get("output", 0),
                                       "total_tokens": info.get("tokens", 0)}})

    async def events():
        yield chunk(cid, created, model, {"role": "assistant", "content": ""})
        if jobs.find(key) is None and _queue.must_wait():   # say so at once, instead of a silent wait
            ahead = _queue.waiting() + 1
            yield chunk(cid, created, model, {"content": f"_Waiting for a turn: {ahead} question(s) ahead._\n\n"})
        job, refused, waited = await begin()
        if refused:
            text = refused
        else:
            reused = job["status"] == "done"
            text = ""
            async for item in wait_for(job):
                if isinstance(item, str):
                    yield chunk(cid, created, model, {"content": item + "\n\n"})
                else:
                    text, _ = finish(item, waited, reused)
        for part in text.split("\n\n"):  # the answer is ready at once; send it paragraph by paragraph
            yield chunk(cid, created, model, {"content": part + "\n\n"})
        yield chunk(cid, created, model, {}, finish="stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


FIRST_PROGRESS = 8      # seconds before the first "still working" line of a long reply
PROGRESS_EVERY = 30     # seconds between such lines (a new step, or every minute at least)
NONSTREAM_WAIT = float(os.environ.get("RAG_NONSTREAM_WAIT", "50"))   # clients that do not stream: then "ask again"


def _took(seconds: float) -> str:
    return f"{seconds:.2f} s" if seconds < 1 else f"{seconds:.1f} s" if seconds < 60 else \
        f"{int(seconds // 60)} min {int(seconds % 60)} s"


def time_line(seconds: float, waited: float, cached: bool = False) -> str:
    """'_Answered in 12.4 s (3.1 s waiting for a turn)_': from the question reaching this server to the answer."""
    took = _took(seconds)
    wait = f" ({waited:.1f} s waiting for a turn)" if waited >= 1 else ""
    return f"_{'From saved answers' if cached else 'Answered'} in {took}{wait}_"


@asynccontextmanager
async def lifespan(app):
    global _queue
    _queue = fairqueue.FairQueue(concurrent_slots(), per_user=QUEUE_PER_USER)
    summary.set_busy_check(lambda: _queue is not None and (_queue.busy > 0 or _queue.waiting() > 0))
    if MULTIUSER:
        if not API_KEY:
            raise SystemExit("RAG_MULTIUSER=1 needs RAG_API_KEY: the user headers are trusted only on calls "
                             "that carry the key (see src/tenancy.py)")
        await run_in_threadpool(model_ids)   # opens the common collections
        print(f"[server] multi-user mode: library {tenancy.LIBRARY_DIR}, cache {cache.kind()}",
              file=sys.stderr, flush=True)
    else:
        await run_in_threadpool(get_library)
        start_watcher()
    import warmup
    warmup.start_background()   # load the models now, not at the first question
    print(f"[server] ready: http://{HOST}:{PORT}/v1  (model id: {MODEL_ID}; {_queue.slots} question(s) at once)", file=sys.stderr, flush=True)
    yield


async def dashboard(request: Request):
    """The trace dashboard (src/dashboard.py), built fresh on each visit. With RAG_API_KEY set,
    open it as /dashboard?key=<the key>, since a browser cannot send the Authorization header."""
    if API_KEY and request.query_params.get("key") != API_KEY and unauthorized(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    import dashboard as dash
    return HTMLResponse(await run_in_threadpool(dash.build))


app = Starlette(routes=[Route("/dashboard", dashboard), Route("/", home), Route("/v1", home), Route("/v1/models", models), Route("/v1/chat/completions", chat, methods=["POST"]), Route("/v1/library/upload", upload, methods=["POST"]),
                         Route("/v1/library/process", process, methods=["PUT"]),
                         Route("/v1/library/forget-user", forget_user, methods=["POST"]),
                         *__import__("a2a_agent").routes(sys.modules[__name__])],   # RAG_A2A=1 (src/a2a_agent.py)
                lifespan=lifespan, middleware=[Middleware(LocalOnly)])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
