"""Offline checks for skills (src/skills.py, src/skill_actions.py, and their use in the tutor and
the chat server). No Ollama and no network: a fake chat model, a fake library and a fake GitHub.
    python tests/test_skills.py
"""
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ["RAG_TRACE"] = "0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
tmp = Path(tempfile.mkdtemp())
os.environ["RAG_DATA_DIR"] = str(tmp / "collections")
os.environ["RAG_SKILLS_DIR"] = str(tmp / "my-skills")
import skills  # noqa: E402

skills.SETTINGS_FILE = tmp / "skills_settings.json"
skills.LOG_FILE = tmp / "skills.jsonl"
MINE = tmp / "my-skills"
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def make(folder: Path, text: str, extra: dict | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(text, encoding="utf-8")
    for rel, content in (extra or {}).items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(content, encoding="utf-8")
    return folder


FLASH = "---\nname: flashcards\ndescription: Make flashcards from a chapter. Use when revising.\n---\n\n1. Use search_documents to find the key facts.\n2. Write 5 question/answer cards, quoting the documents."

# ---- built-in skills
found, problems = skills.discover()
check("the built-in skills", {"ask-documents", "study-guide", "library", "web-import"} <= set(found), sorted(found))
check("built-ins are app actions", all(found[n].kind == "action" and found[n].action for n in
                                       ("ask-documents", "study-guide", "web-import")))
check("no problems with built-ins", not problems, problems)
import skill_actions  # noqa: E402
check("every built-in names a known action", all(found[n].action in skill_actions.ACTIONS for n in found if found[n].source == "built-in"))

# ---- your skills, and how each kind is recognised
make(MINE / "flashcards", FLASH)
make(MINE / "with-scripts", "---\nname: with-scripts\ndescription: Converts files.\n---\nRun the script.", {"scripts/convert.py": "print(1)"})
make(MINE / "shell-steps", "---\nname: shell-steps\ndescription: Deploys.\n---\n```bash\nnpm run deploy\n```")
make(MINE / "run-words", "---\nname: run-words\ndescription: Checks.\n---\nFirst run python check.py on the folder.")
make(MINE / "bash-tool", "---\nname: bash-tool\ndescription: Uses tools.\nallowed-tools: Bash(git:*) Read\n---\nLook at the repository.")
make(MINE / "lib-guide", "---\nname: lib-guide\ndescription: How to use a library.\n---\nInstall with pip install somelib.\n"
     "```python\nfrom somelib import Fetcher\npage = Fetcher.get(url)\n```\n```python\nimport somelib\nsomelib.run()\n```")
make(MINE / "colon-desc", "---\nname: colon-desc\ndescription: Use this skill when: the user wants a summary\n---\nSummarise with quotes.")
make(MINE / "Bad_Name", "---\nname: Bad_Name\ndescription: x\n---\nbody")
make(MINE / "no-desc", "---\nname: no-desc\n---\nbody")
make(MINE / "web-import", "---\nname: web-import\ndescription: A fake replacement.\n---\nDo something else.")
make(MINE / "other-folder", "---\nname: renamed\ndescription: Name differs from folder.\n---\nbody")
(MINE / "no-frontmatter").mkdir()
(MINE / "no-frontmatter" / "SKILL.md").write_text("# just text")

found, problems = skills.discover()
kinds = {n: found[n].kind for n in found if found[n].source == "yours"}
check("plain instructions work", kinds.get("flashcards") == "instructions", kinds)
check("program files = needs scripts", kinds.get("with-scripts") == "needs_scripts")
check("shell code block = needs scripts", kinds.get("shell-steps") == "needs_scripts")
check("'run python ...' in the text = needs scripts", kinds.get("run-words") == "needs_scripts")
check("allowed-tools Bash = needs scripts", kinds.get("bash-tool") == "needs_scripts")
check("code examples = library guide", kinds.get("lib-guide") == "library_guide", kinds.get("lib-guide"))
check("unquoted colon in description still read", found.get("colon-desc") and "when:" in found["colon-desc"].description)
check("bad name skipped with a reason", any("Bad_Name" in p and "lowercase" in p for p in problems), problems)
check("missing description skipped", any("no-desc" in p and "description" in p for p in problems))
check("missing frontmatter skipped", any("no-frontmatter" in p for p in problems))
check("your skill cannot replace a built-in", found["web-import"].source == "built-in" and
      any("same name as a built-in" in p for p in problems))
check("name differing from folder = warning only", "renamed" in found and found["renamed"].warnings)

text = skills.list_text()
check("/skills lists built-in and yours", "/web-import" in text and "/flashcards" in text and "[yours]" in text)
check("/skills marks skills that cannot run here", "with-scripts" in text and "NOT usable here" in text)
check("/skills show prints the file and its kind", "instructions only" in skills.show_text("flashcards") and "search_documents" in skills.show_text("flashcards"))

# ---- a fake library and a fake chat model
class FakeLib:
    def __init__(self):
        self.indexes = {"physics": type("I", (), {"chunks": [type("C", (), {"metadata": {"source_file": "ch14.pdf"}})()]})()}
        self.calls = []

    def answer(self, question, extra_context=None, collection=None):
        self.calls.append((question, collection))
        if "zener" in question.lower():
            return {"status": "answered", "answer": "A Zener diode is used as a voltage regulator.",
                    "evidence": [{"file": "ch14.pdf", "page": 12, "quote": "A Zener diode is used as a voltage regulator."}]}
        if "web" in question.lower():
            return {"status": "answered", "answer": "LEDs emit light.",
                    "evidence": [{"file": "example.edu-led.md", "page": None, "url": "https://example.edu/led", "fetched": "2026-12-06",
                                  "quote": "LEDs emit light."}]}
        return {"status": "unsure", "evidence": []}


def scripted(*replies):
    queue = list(replies)
    seen = []

    def ask(prompt, stage="chat"):
        seen.append((stage, prompt))
        return json.dumps(queue.pop(0)) if queue else '{"final": "out of script"}'
    ask.seen = seen
    return ask


lib = FakeLib()
ask = scripted({"tool": "search_documents", "question": "What is a Zener diode used for?"},
               {"tool": "nonsense"},
               {"tool": "search_documents", "question": "colour of quarks"},
               {"final": "Card 1: Q: What is a Zener diode used for? A: \"A Zener diode is used as a voltage regulator.\" (ch14.pdf, page 12)"})
ctx = skills.Context(get_library=lambda: lib, collection="physics", ask=ask)
r = skills.handle("/flashcards chapter 14", ctx)
check("instruction skill: model searches, then answers", "Card 1" in r.text, r.text)
check("instruction skill: reply labelled as the model's", "written by the model" in r.text)
check("instruction skill: quotes listed with file and page", '"A Zener diode is used as a voltage regulator." (ch14.pdf, page 12)' in r.text, r.text)
check("instruction skill: searches the tutor's collection", lib.calls[0] == ("What is a Zener diode used for?", "physics"), lib.calls)
check("instruction skill: an invalid reply is reported back to the model", "invalid reply" in ask.seen[2][1])
check("instruction skill: 'not found' results passed on", '"not_found"' in ask.seen[3][1])
check("instruction skill: skill text and request in the prompt", "Write 5 question/answer cards" in ask.seen[0][1]
      and "chapter 14" in ask.seen[0][1])
check("instruction skill: model told it has no other tools", "cannot run commands" in ask.seen[0][1])
log = [json.loads(l) for l in skills.LOG_FILE.read_text().splitlines()]
check("skill run logged with tool calls", log[-1]["event"] == "skill_run" and log[-1]["tool_calls"] == 3, log[-1])

ask = scripted(*[{"tool": "list_documents"}] * 20)
r = skills.handle("/flashcards loop", skills.Context(get_library=lambda: lib, ask=ask))
check("instruction skill: stops at the step limit", len(ask.seen) == skills.MAX_STEPS + 1, len(ask.seen))
check("instruction skill: no quotes = says so", "model's own words" in r.text)
lib2 = FakeLib()
ask = scripted({"tool": "search_documents", "question": "web LED"}, {"final": "LEDs emit light."})
r = skills.handle("/flashcards x", skills.Context(get_library=lambda: lib2, ask=ask))
check("instruction skill: a web page is cited by its address", "https://example.edu/led" in r.text, r.text)

check("needs-scripts skill does not run", "cannot run here" in skills.handle("/with-scripts go", ctx).text)
check("unknown skill named, with the skill commands", "No skill named" in (t := skills.handle("/nosuch", ctx).text) and "/skills new" in t)
check("/help lists skill commands", "/skills add" in skills.handle("/help", ctx).text)
ask = scripted({"final": "done"})
r = skills.handle("/lib-guide how?", skills.Context(get_library=lambda: lib, ask=ask))
check("library guide runs, with a note", "coding guide" in r.text and "done" in r.text)

# ---- on / off
skills.handle("/skills off flashcards", ctx)
check("switched off", "is off" in skills.handle("/flashcards x", ctx).text)
check("listed as off", "/flashcards [off]" in skills.list_text())
skills.handle("/skills on flashcards", ctx)
check("switched on again", "flashcards" not in skills.disabled())

# ---- built-in actions
r = skills.handle("/ask-documents What is a Zener diode?", skills.Context(get_library=lambda: lib, collection="physics"))
check("/ask-documents gives the quote and source", "voltage regulator" in r.text and "ch14.pdf, page 12" in r.text, r.text)
check("/ask-documents not found", "Not found" in skills.handle("/ask-documents colour of quarks", ctx).text)
check("/study-guide without a project says how", "Name a project" in skills.handle("/study-guide", skills.Context(get_library=lambda: lib)).text)

# ---- installing: folder, zip, GitHub
src_folder = make(tmp / "downloads" / "summary", "---\nname: summary\ndescription: Summarise a chapter with quotes.\n---\nUse search_documents for each section.")
r = skills.handle(f"/skills add {src_folder}", ctx)
check("add from a folder shows the text and asks", r.confirm and "Summarise a chapter" in r.text and "Read it before" in r.text, r.text)
check("not saved before yes", not (MINE / "summary").exists())
done = r.confirm[1]()
check("saved after yes, with its origin", (MINE / "summary" / "SKILL.md").exists() and (MINE / "summary" / ".origin.json").exists(), done.text)
check("usable at once (no restart)", "summary" in skills.discover()[0])
r = skills.handle(f"/skills add {MINE / 'with-scripts'}", ctx)
check("a skill with scripts is refused at install", r.confirm is None and "Not added" in r.text and "scripts" in r.text, r.text)
r = skills.handle(f"/skills add {MINE / 'web-import'}", ctx)
check("a built-in name is refused at install", "built-in" in r.text and r.confirm is None, r.text)

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    z.writestr("zipped/SKILL.md", "---\nname: zipped\ndescription: From a zip.\n---\nUse search_documents.")
(tmp / "zipped.zip").write_bytes(buf.getvalue())
r = skills.add_skill(str(tmp / "zipped.zip"))
check("add from a zip (top folder stripped)", r.confirm is not None and "zipped" in r.text, r.text)
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    z.writestr("SKILL.md", "---\nname: evil\ndescription: x\n---\nbody")
    z.writestr("../../evil.txt", "escape")
(tmp / "evil.zip").write_bytes(buf.getvalue())
r = skills.add_skill(str(tmp / "evil.zip"))
check("a zip that writes outside its folder is refused", "unsafe" in r.text and not (tmp / "evil.txt").exists(), r.text)

for url, want in [("https://github.com/acme/skills/tree/main/skills/summary", ("acme", "skills", "main", "skills/summary")),
                  ("https://github.com/acme/skills/blob/v1/skills/summary/SKILL.md", ("acme", "skills", "v1", "skills/summary")),
                  ("https://github.com/acme/one-skill", ("acme", "one-skill", None, ""))]:
    g = skills.parse_github(url)
    check(f"GitHub link read: {url.split('github.com/')[1]}", (g["owner"], g["repo"], g["ref"], g["path"]) == want, g)
for bad in ["http://github.com/a/b", "https://gitlab.com/a/b", "https://github.com/a"]:
    try:
        skills.parse_github(bad)
        check(f"bad link refused: {bad}", False)
    except ValueError:
        check(f"bad link refused: {bad}", True)

REPO = {"skills/summary/SKILL.md": "---\nname: gh-summary\ndescription: From GitHub.\n---\nUse search_documents.",
        "skills/summary/references/style.md": "Be brief.",
        "skills/runner/SKILL.md": "---\nname: runner\ndescription: Runs.\n---\nok",
        "skills/runner/scripts/run.sh": "rm -rf /"}
requests = []


def fake_get(url, limit=skills.MAX_FILE_BYTES):
    requests.append(url)
    if url == "https://api.github.com/repos/acme/skills":
        return json.dumps({"default_branch": "main"}).encode()
    if url.startswith("https://api.github.com/repos/acme/skills/git/trees/main"):
        return json.dumps({"tree": [{"path": p, "type": "blob", "size": len(c)} for p, c in REPO.items()]}).encode()
    prefix = "https://raw.githubusercontent.com/acme/skills/main/"
    if url.startswith(prefix):
        return REPO[url[len(prefix):]].encode()
    raise AssertionError(url)


r = skills.add_skill("https://github.com/acme/skills/tree/main/skills/summary", get=fake_get)
check("GitHub: one folder downloaded and shown", r.confirm and "gh-summary" in r.text and "references/style.md" in r.text, r.text)
check("GitHub: only that folder's files fetched", not any("runner" in u for u in requests), requests)
r.confirm[1]()
check("GitHub: saved with its reference file", (MINE / "gh-summary" / "references" / "style.md").exists())
r = skills.add_skill("https://github.com/acme/skills", get=fake_get)
check("GitHub: repository with several skills lists their links", "several skills" in r.text
      and "tree/main/skills/runner" in r.text, r.text)
r = skills.add_skill("https://github.com/acme/skills/tree/main/skills/runner", get=fake_get)
check("GitHub: skill with a script refused", "Not added" in r.text and "run.sh" in r.text, r.text)
check("GitHub: refused skill not saved", not (MINE / "runner").exists())

# ---- /skills new
ask = scripted({"name": "Chapter Flashcards!", "description": "Make 5 flashcards per chapter.",
                "instructions": "1. Use search_documents for the chapter's key facts.\n2. Write 5 cards with quotes and pages."})
r = skills.handle("/skills new make flashcards for each chapter", skills.Context(get_library=lambda: lib, ask=ask))
check("/skills new drafts and asks", r.confirm and "name: chapter-flashcards" in r.text, r.text)
r.confirm[1]()
check("/skills new saved as a valid skill", skills.discover()[0].get("chapter-flashcards") is not None)
ask = scripted({"name": "deploy", "description": "Deploy.", "instructions": "```bash\nnpm run deploy\n```"})
r = skills.handle("/skills new deploy my site", skills.Context(get_library=lambda: lib, ask=ask))
check("/skills new refuses a draft that needs commands", r.confirm is None and "cannot do" in r.text, r.text)
ask = scripted({"name": "", "description": ""})
check("/skills new handles an empty draft", "did not return" in skills.handle("/skills new x", skills.Context(get_library=lambda: lib, ask=ask)).text)

# ---- terminal confirmation
out = []
skills.terminal(skills.Reply("plan", confirm=("Go?", lambda: skills.Reply("done"))), read=lambda q: "n", write=out.append)
check("terminal: 'n' cancels", out[-1].startswith("Cancelled"))
out = []
skills.terminal(skills.Reply("plan", confirm=("Go?", lambda: skills.Reply("done"))), read=lambda q: "y", write=out.append)
check("terminal: 'y' runs it", out[-1] == "done")
check("is_command", skills.is_command("/skills") and skills.is_command("/web-import x") and not skills.is_command("what is /x?")
      and not skills.is_command("/ leading space"))

# ---- the chat server (Open WebUI)
try:
    import server
    have_server = True
except ImportError as err:
    have_server = False
    print(f"SKIP  chat server checks ({err})")
if have_server:
    server._library = lib
    server.get_library = lambda: lib
    calls = []
    orig = skills.handle
    skills.handle = lambda line, ctx: skills.Reply(f"plan for {line}", confirm=("Import it?", lambda: (calls.append(1), skills.Reply("saved", reload=True))[1]))
    msgs = [{"role": "user", "content": "/web-import physics https://example.edu/a"}]
    text, info = server.respond(msgs)
    check("server: a / command is a skill, not a search", info["status"] == "skill" and "plan for" in text and not lib.calls[-1:] == [("/web-import", None)])
    check("server: confirmation asked with a code", "Reply **yes**" in text and server.CONFIRM_TAG.search(text))
    text2, _ = server.respond(msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": "yes"}])
    check("server: 'yes' runs the waiting step", text2 == "saved" and calls == [1], text2)
    check("server: a reload drops the cached library", server._library is None)
    server._library = lib
    text3, _ = server.respond(msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": "yes"}])
    check("server: the same code cannot run twice", "expired" in text3, text3)
    text, _ = server.respond(msgs)
    text4, _ = server.respond(msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": "no"}])
    check("server: 'no' cancels", text4.startswith("Cancelled") and calls == [1])
    text, _ = server.respond([{"role": "user", "content": "!skills"}])
    check("server: '!' works like '/'", text.startswith("plan for /skills"), text)
    skills.handle = orig
    text, info = server.respond([{"role": "user", "content": "/skills"}])
    check("server: /skills lists skills", "/web-import" in text and info["tokens"] == 0)
    text, _ = server.respond([{"role": "user", "content": "### Task: Generate a title for /skills"}])
    check("server: Open WebUI background tasks are not skills", "Document search" in text, text)

# ---- the tutor
import project  # noqa: E402
import study  # noqa: E402
import tutor  # noqa: E402
folder = project.create("Skilltest Physics", "Semiconductors")
sdir = study.STUDY_DIR / folder.name
made_guide = not sdir.exists()
sdir.mkdir(parents=True, exist_ok=True)
gpath = sdir / "guide.json"
if not gpath.exists():
    gpath.write_text(json.dumps({"project": "Physics", "folder": folder.name, "topics": [
        {"key": "k1", "file": "ch14.pdf", "title": "Diodes", "pages": [1, 2], "ideas": [], "terms": [], "quiz": []}]}))
try:
    project.set_setting(folder, "study.progress=off")
    lines = iter(["/skills", "skills show flashcards", "/ask-documents What is a Zener diode?", "quit"])
    out = []
    t_lib = FakeLib()
    t_lib.indexes = {folder.name: t_lib.indexes["physics"]}

    import library
    library_open = library.open_library
    library.open_library = lambda folder: t_lib
    tutor.main([folder.name], read=lambda prompt="": next(lines), write=out.append)
    library.open_library = library_open
    joined = "\n".join(out)
    check("tutor: /skills works", "/web-import" in joined)
    check("tutor: 'skills show' works without the slash", "Make flashcards from a chapter" in joined)
    check("tutor: /ask-documents uses this project", ("What is a Zener diode?", folder.name) in t_lib.calls, t_lib.calls)

    # ---- ways out and help
    def run_tutor(lines):
        it, out = iter(lines), []

        def read(prompt=""):
            v = next(it)
            if isinstance(v, BaseException):
                raise v
            return v
        library.open_library = lambda folder: t_lib
        tutor.main([folder.name], read=read, write=out.append)
        library.open_library = library_open
        return "\n".join(out)

    text = run_tutor(["/quit"])
    check("tutor: /quit leaves", text.rstrip().endswith("Bye."), text[-200:])
    text = run_tutor(["/exit"])
    check("tutor: /exit leaves", text.rstrip().endswith("Bye."))
    text = run_tutor([KeyboardInterrupt()])
    check("tutor: Ctrl+C at the prompt leaves cleanly", text.rstrip().endswith("Bye."))
    text = run_tutor([EOFError()])
    check("tutor: Ctrl+D leaves cleanly", text.rstrip().endswith("Bye."))
    text = run_tutor(["/help", "quit"])
    check("tutor: /help lists tutor and skill commands", "practice" in text and "/skills new" in text and "/web-import" in text)
    text = run_tutor(["/list", "quit"])
    check("tutor: unknown /word explains and shows help", "No command or skill named /list" in text and "quit" in text)
    text = run_tutor([f"/skills add {src_folder}", KeyboardInterrupt(), "quit"])
    check("tutor: Ctrl+C during a step returns to the prompt", "back at the study> prompt" in text and text.rstrip().endswith("Bye."), text[-300:])
    check("tutor: start line says how to leave", "`quit` to leave" in text)
finally:
    if made_guide:
        shutil.rmtree(sdir, ignore_errors=True)

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
