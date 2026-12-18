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
    folder = _folder(name)
    if folder is None:
        return Reply(f"No project named {name!r}. Projects: {_names()}")
    import study
    guide = study.STUDY_DIR / folder.name / "guide.json"
    if guide.exists():
        import tutor
        t = tutor.Tutor(folder)
        return Reply(t.path() + f"\n\nRead it: {study.STUDY_DIR / folder.name / 'guide.html'}\n"
                     f"Learn with quizzes: python src/tutor.py {folder.name}")

    def build() -> Reply:
        g = study.build(folder)
        st = g.get("stats", {})
        return Reply(f"Study guide built for {folder.name}: {len(g.get('topics', []))} topics. "
                     f"({st.get('minutes', '?')} minutes)\nRead it: {study.STUDY_DIR / folder.name / 'guide.html'}\n"
                     f"Learn with quizzes: python src/tutor.py {folder.name}")

    return Reply(f"{folder.name} has no study guide yet. Building one uses the chat model and can take "
                 "many minutes for a long document.",
                 confirm=(f"Build the study guide for {folder.name} now?", build))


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
        return Reply("\n".join(rs.runs()[:20]) or "No research runs yet.")
    req = rs.parse_request(text)
    lib = ctx.get_library()
    try:
        if "resume" in req:
            state = rs.run(lib, "", run_id=req["resume"], folder_for=_folder, progress=ctx.progress)
        else:
            if not req["question"]:
                return Reply(RESEARCH_HELP)
            names = getattr(lib, "indexes", {})
            collection = req["collection"] or (ctx.collection if ctx.collection in names else None)
            question = req["question"]
            state = rs.run(lib, question, depth=req["depth"], collection=collection, folder_for=_folder,
                           progress=ctx.progress)
    except (FileNotFoundError, ValueError) as err:
        return Reply(f"Research could not start: {err}")
    return Reply(state["report"] + f"\n\nReport file: {state['path']}", reload=state["reload"])


ACTIONS = {"research": research, "ask_documents": ask_documents, "study_guide": study_guide, "library": library, "web_import": library}
