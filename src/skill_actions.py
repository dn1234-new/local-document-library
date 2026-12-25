"""The app actions that built-in skills run (named by `metadata: rag-action:` in their SKILL.md).

Each action takes (request text, skills.Context) and returns a skills.Reply. The design choice
(2026-12-06): turnkey, so library actions run at once; every change can be reversed with undo.
Building a study guide still asks first, because it takes many minutes.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import project as projects  # noqa: E402
from skills import Context, Reply, _where  # noqa: E402


def _folder(name: str) -> Path | None:
    try:
        return projects.find(name)
    except SystemExit:
        return None


def _names() -> str:
    return ", ".join(f.name for f in projects.projects().values()) or "(none)"


# ---------- /ask-documents ----------

def ask_documents(request: str, ctx: Context) -> Reply:
    question = request.strip()
    if not question:
        return Reply("Type a question after /ask-documents, e.g. /ask-documents @physics What is a Zener diode?")
    lib = ctx.get_library()
    collection = ctx.collection if ctx.collection in getattr(lib, "indexes", {}) and not question.startswith("@") else None
    result = lib.answer(question, collection=collection)
    ev = result.get("evidence") or []
    if result["status"] == "answered":
        out = [result["answer"], "", f"Source: {_where(ev[0])} (the document's own words)"]
        out += [f"  Also close: ({_where(e)}) {e['quote'][:200]}" for e in ev[1:3]]
        return Reply("\n".join(out))
    if result["status"] == "clarify":
        return Reply("The documents answer this differently depending on a detail. "
                     f"{result.get('clarifying_question')}\nAsk again with that detail.\n" +
                     "\n".join(f"  - ({_where(e)}) {e['quote'][:200]}" for e in ev))
    return Reply("Not found: the documents do not answer this.")


# ---------- /study-guide ----------

def study_guide(request: str, ctx: Context) -> Reply:
    name = request.strip() or ctx.collection or ""
    if not name:
        return Reply(f"Name a project: /study-guide <project>. Projects: {_names()}")
    folder = (ctx.read_folder or _folder)(name)
    if folder is None:
        return Reply(f"No project named {name!r}. Projects: {_names()}" if ctx.read_folder is None else
                     f"No collection named {name!r}: use my-documents or a common collection's name.")
    import study
    out = ctx.study_dir(folder) if ctx.study_dir else study.STUDY_DIR / folder.name
    shown = name if ctx.read_folder else folder.name

    def where() -> str:
        if not ctx.paths:
            return ""
        return f"\n\nRead it: {out / 'guide.html'}\nLearn with quizzes: python src/tutor.py {folder.name}"

    if (out / "guide.json").exists():
        import tutor
        return Reply(tutor.Tutor(folder, study_dir=out).path() + where())
    why = ctx.may_build(folder) if ctx.may_build else None
    if why:
        return Reply(f"Not built: {why}")

    def build() -> Reply:
        import contextlib
        import tracer
        source = tracer.SOURCE
        try:
            with (ctx.long_job() if ctx.long_job else contextlib.nullcontext()):
                g = study.build(folder, out_dir=out)
        except RuntimeError as err:
            return Reply(f"Not built now: {err}")
        finally:
            tracer.SOURCE = source   # study.build marks traces as "study"; the server's stay "chat"
        st = g.get("stats", {})
        text = f"Study guide built for {shown}: {len(g.get('topics', []))} topics. ({st.get('minutes', '?')} minutes)"
        if not ctx.paths:
            import tutor
            text += "\n\n" + tutor.Tutor(folder, study_dir=out).path()
        return Reply(text + where())

    return Reply(f"{shown} has no study guide yet. Building one uses the chat model and can take "
                 "many minutes for a long document.",
                 confirm=(f"Build the study guide for {shown} now?", build))


# ---------- /library (and /web-import, the same) ----------

LIBRARY_HELP = """/library add <collection> <file or url>     add a document or a web page
/library list <collection>                  the collection's sources (files and web pages)
/library remove <collection> <file>         move one source out of the collection (to removed/, not deleted)
/library undo <collection>                  reverse the last add, crawl, refresh or remove; again to go further
/library crawl <collection> <url> [N]       a page and up to N-1 linked pages under it (N at most 20)
/library refresh <collection>               fetch the saved web pages again; update the changed ones
In the tutor, <collection> can be left out: it is the project you are studying.
Everything is done at once (no questions); `undo` is the way back. /web-import works the same."""
SUBS = ("add", "list", "remove", "undo", "crawl", "refresh", "sources")


def library(request: str, ctx: Context) -> Reply:
    import sources
    import webimport as w
    parts = request.split()
    if not parts or parts[0].lower() in ("help", "?"):
        return Reply(LIBRARY_HELP)
    sub = parts[0].lower() if parts[0].lower() in SUBS else "add"
    args = parts[1:] if parts[0].lower() in SUBS else parts
    sub = "list" if sub == "sources" else sub
    find = ctx.folder_for or _folder
    try:
        # the collection may be left out in the tutor (and anywhere when the first word is not one)
        if ctx.collection and (not args or find(args[0]) is None):
            args = [ctx.collection] + args
        if not args:
            return Reply(LIBRARY_HELP)
        folder = find(args[0])
    except PermissionError as err:
        return Reply(f"Not allowed: {err}")
    if folder is None:
        return Reply(f"No collection named {args[0]!r}. Collections: {_names()}")
    rest = args[1:]
    if ctx.check_item and sub in ("add", "crawl") and rest:
        why = ctx.check_item(" ".join(rest) if sub == "add" else rest[0])
        if why:
            return Reply(f"Not added: {why}")
    if sub == "list":
        return Reply(sources.list_sources(folder))
    if sub == "undo":
        return Reply(sources.undo(folder), reload=True)
    if sub == "refresh":
        if not w.saved_pages(folder):
            return Reply(f"No saved web pages in {folder.name}.")
        return Reply("\n".join(w.refresh(folder)) + f"\n`/library undo {folder.name}` reverses this.", reload=True)
    if not rest:
        return Reply(LIBRARY_HELP)
    if sub == "remove":
        try:
            return Reply(sources.remove(folder, rest[0]), reload=True)
        except sources.SourceError as err:
            return Reply(f"Not removed: {err}\n\n" + sources.list_sources(folder))
    if sub == "crawl":
        try:
            url = w.check_url(rest[0])
            limit = min(int(rest[1]) if len(rest) > 1 and rest[1].isdigit() else 10, w.MAX_CRAWL_PAGES)
            urls = w.crawl_plan(url, limit)
        except w.WebImportError as err:
            return Reply(f"Not added: {err}")
        return Reply("\n".join(w.crawl(folder, urls)) + f"\n`/library undo {folder.name}` reverses this crawl.",
                     reload=True)
    item = " ".join(rest)
    try:
        note = sources.add(folder, item)
    except sources.SourceError as err:
        return Reply(f"Not added: {err}")
    return Reply(note + f"\nSearched from the next question. `/library undo {folder.name}` reverses it.", reload=True)


# ---------- /research ----------

RESEARCH_HELP = """/research <question>                 a short report from your documents, every sentence checked against quotes
/research quick|standard|deep <question>   2, 4 or 6 sub-questions (standard unless RAG_RESEARCH_DEPTH says otherwise)
/research @<collection> <question>   search only that collection
/research resume <run id>            finish a run that stopped
/research list                       earlier runs
Takes a few minutes (several searches and model calls). Reports are saved in research/<run id>/report.md."""


def research(request: str, ctx: Context) -> Reply:
    import research as rs
    text = request.strip()
    if not text or text.lower() in ("help", "?"):
        return Reply(RESEARCH_HELP)
    if text.lower() == "list":
        return Reply("\n".join(rs.runs(ctx.research_dir)[:20]) or "No research runs yet.")
    import contextlib
    req = rs.parse_request(text)
    lib = ctx.get_library()
    # Multi-user mode: web pages found for gaps go to the user's own documents, runs to their own folder.
    folder_for = (lambda name: ctx.folder_for("my-documents")) if ctx.folder_for else _folder
    try:
        with (ctx.long_job() if ctx.long_job else contextlib.nullcontext()):
            if "resume" in req:
                state = rs.run(lib, "", run_id=req["resume"], folder_for=folder_for, progress=ctx.progress,
                               folder=ctx.research_dir)
            else:
                if not req["question"]:
                    return Reply(RESEARCH_HELP)
                names = getattr(lib, "indexes", {})
                # The tutor's collection is the default scope; in multi-user mode (folder_for set) the
                # context's collection only says where the user's own files go, so a question searches
                # everything they may read (common and their own) unless they name a collection.
                default = None if ctx.folder_for else ctx.collection
                collection = req["collection"] or (default if default in names else None)
                question = req["question"]
                state = rs.run(lib, question, depth=req["depth"], collection=collection, folder_for=folder_for,
                               progress=ctx.progress, folder=ctx.research_dir)
    except (FileNotFoundError, ValueError) as err:
        return Reply(f"Research could not start: {err}")
    except RuntimeError as err:
        return Reply(f"Research not started: {err}")
    where = f"\n\nReport file: {state['path']}" if ctx.paths else f"\n\nRun id: {state['run_id']}"
    return Reply(state["report"] + where, reload=state["reload"])


ACTIONS = {"research": research, "ask_documents": ask_documents, "study_guide": study_guide, "library": library, "web_import": library}
