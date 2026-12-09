"""Offline checks for projects (src/project.py) and the study guide build (src/study.py, phase A).
No Ollama: a fake embedder, a fake chat model, PDFs made here with reportlab.
    python tests/test_study.py
"""
import json
import os
import re
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

os.environ["RAG_TRACE"] = "0"
os.environ["RAG_STORE"] = "memory"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import embedder  # noqa: E402
import ingest  # noqa: E402
import meter  # noqa: E402
import project  # noqa: E402
import rag  # noqa: E402
import study  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def fake_vec(text: str, dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().replace("?", " ").replace(".", " ").replace(":", " ").split():
        v[zlib.crc32(w.encode()) % dim] += 1.0
    v[0] += 0.01
    return v


tmp = Path(tempfile.mkdtemp())
embedder.embed_texts = lambda texts: [fake_vec(t) for t in texts]
rag._embed_query = fake_vec
rag.embed_texts = embedder.embed_texts
ingest.CACHE = rag.CACHE = tmp / "cache"
for mod in (rag, ingest):
    mod.STORE = "memory"

# ---- the documents: a PDF with headings (big bold type), one with an outline, a txt, an md
FIXTURES = ROOT / "tests" / "fixtures"   # the PDFs below, made once with reportlab and kept

SECTIONS = {
    "Diodes": ["A diode lets current flow in one direction only.", "The knee voltage of silicon is 0.7 volts."],
    "Rectifiers": ["Rectification converts alternating current into direct current.", "A bridge rectifier uses four diodes."],
    "Transistors": ["A transistor has an emitter, a base and a collector.", "Transistors can amplify small signals."],
    "Logic Gates": ["An AND gate gives one only when both inputs are one.", "A NOT gate inverts its input."],
}


def make_pdf(path: Path, outline: bool) -> None:
    kept = FIXTURES / f"study_{'bookmarked' if outline else 'electronics'}.pdf"
    if kept.exists():
        shutil.copy2(kept, path)
        return
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("test")
    for n, (title, sents) in enumerate(SECTIONS.items()):
        c.setFont("Helvetica", 9)
        c.drawString(72, 810, "Electronics notes running header")   # repeats on every page: not a heading
        c.setFont("Helvetica-Bold", 18)
        c.drawString(72, 770, title)
        if outline:
            c.bookmarkPage(f"s{n}")
            c.addOutlineEntry(title, f"s{n}", level=0)
        c.setFont("Helvetica", 11)
        y = 740
        for rep in range(23):   # enough text per section to be a topic of its own (> MIN_TOPIC_CHARS)
            for s in sents:
                c.drawString(72, y, s)
                y -= 14
            if y < 80:
                break
        c.showPage()
    c.save()
    FIXTURES.mkdir(exist_ok=True)
    shutil.copy2(path, kept)


lib_root = tmp / "collections"
lib_root.mkdir()
os.environ["RAG_DATA_DIR"] = str(lib_root)
src = tmp / "incoming"
src.mkdir()
make_pdf(src / "electronics.pdf", outline=False)
make_pdf(src / "bookmarked.pdf", outline=True)
(src / "notes.txt").write_text("\n\n".join(f"Paragraph {i}. " + "Ohm's law relates voltage, current and resistance. " * 12
                                           for i in range(12)), encoding="utf-8")
(src / "guide.md").write_text("\n\n".join(f"# Chapter {i}\n\n" + f"Chapter {i} explains topic {i} in detail. " * 45
                                          for i in range(1, 5)), encoding="utf-8")
(src / "image.png").write_bytes(b"\x89PNG")

# ---- projects
folder = project.create("Physics exam", "Electronics revision")
check("create makes a folder named after the project", folder == lib_root / "physics-exam" and folder.is_dir())
st = project.read_settings(folder)
check("a new project has the default study settings",
      st["name"] == "Physics exam" and st["study"] == {"scope": "project", "progress": None}, str(st))
try:
    project.create("physics EXAM")
    check("a second project with the same name is refused", False)
except SystemExit:
    check("a second project with the same name is refused", True)
rep = project.add(folder, [str(src / n) for n in ("electronics.pdf", "notes.txt", "image.png")])
check("add copies readable files and skips others", rep[0].startswith("added") and rep[1].startswith("added")
      and rep[2].startswith("skipped") and "only" in rep[2], str(rep))
check("add does not overwrite without --replace", project.add(folder, [str(src / "notes.txt")])[0].startswith("skipped"))
check("find works by display name, folder name and any case",
      project.find("Physics exam") == project.find("physics-exam") == project.find("PHYSICS EXAM") == folder)
check("files lists the project's documents", [p.name for p in project.files(folder)] == ["electronics.pdf", "notes.txt"])
moved = project.remove(folder, "notes.txt")
check("remove moves the file out of the library, never deletes",
      moved.exists() and lib_root not in moved.parents and not (folder / "notes.txt").exists())
project.set_setting(folder, "study.progress=on")
check("settings are saved", project.read_settings(folder)["study"]["progress"] == "on")
for bad in ("study.scope=file:missing.pdf", "study.progress=maybe", "colour=red"):
    try:
        project.set_setting(folder, bad)
        check(f"a bad setting is refused: {bad}", False)
    except SystemExit:
        check(f"a bad setting is refused: {bad}", True)
check("an existing collection folder is a project too", "physics-exam" in [f.name for f in project.projects().values()])
check("the settings file still loads as a collection", json.loads((folder / "collection.json").read_text())["description"])

# ---- topics
how, topics = study.find_topics(folder / "electronics.pdf")
check("headings by type size are found, the running header is not",
      [t["title"] for t in topics] == list(SECTIONS), f"{how}: {[t['title'] for t in topics]}")
check("each topic has its page", [t["pages"] for t in topics] == [[1, 1], [2, 2], [3, 3], [4, 4]],
      str([t["pages"] for t in topics]))
check("each topic's text is its own section", "bridge rectifier" in topics[1]["text"]
      and "bridge rectifier" not in topics[0]["text"])
how, topics = study.find_topics(src / "bookmarked.pdf")
check("a PDF outline is used when there is one", how == "outline" and [t["title"] for t in topics] == list(SECTIONS), how)
how, topics = study.find_topics(src / "notes.txt")
check("plain text without headings is split into parts", how == "page groups" and len(topics) >= 1
      and all(t["title"].startswith("Part") for t in topics), f"{how} {[t['title'] for t in topics]}")
how, topics = study.find_topics(src / "guide.md")
check("markdown headings are used", how == "markdown headings" and [t["title"] for t in topics][0] == "Chapter 1",
      f"{how} {[t['title'] for t in topics]}")
small = study._merge_small([{"title": "Introduction", "titles": ["Introduction"], "text": "x" * 100},
                            {"title": "A", "titles": ["A"], "text": "a" * 3000},
                            {"title": "B", "titles": ["B"], "text": "b" * 200},
                            {"title": "C", "titles": ["C"], "text": "c" * 3000}])
check("a short title page joins the next topic and takes its title; a short section joins the one before",
      [t["title"] for t in small] == ["A", "C"] and small[0]["titles"] == ["A", "B"], str([(t["title"], t["titles"]) for t in small]))
parts = study._parts("[page 1]\n" + ("word " * 1000 + "\n\n") * 8)
check("long topics are cut into parts that fit the model's window",
      len(parts) > 1 and all(len(p) <= study.PART_CHARS + 50 for p in parts) and all(p.lstrip().startswith("[page") for p in parts))

# ---- build, with a fake model that copies one sentence (supported) and invents one (not)
calls = []
CHECK_REPLY = {}


class Reply:
    def __init__(self, content):
        self.content, self.usage_metadata = content, {"input_tokens": 1000, "output_tokens": 200}


def fake_check(prompt):
    """The checker: picks the sentence that contains the statement (or its meaning / answer)."""
    stmt = prompt.split("Statement: ", 1)[1].split("\n", 1)[0]
    wanted = [stmt] + stmt.split(": ", 1)[1:] + stmt.split(" Answer: ", 1)[1:]
    options = re.findall(r"^\[(\d+)\] (.*)$", prompt, re.M)
    for n, text in options:
        if any(w.strip() and w.strip().rstrip(".") in text for w in wanted):
            return json.dumps({"choice": int(n)})
    return json.dumps({"choice": 0})


def fake_ask(prompt, stage="chat"):
    calls.append(stage)
    if stage == "study_section":   # the section chooser: the section whose heading shares a word with the question
        q = prompt.split("Question: ", 1)[1].split("\n", 1)[0].lower()
        opts = re.findall(r"^\[(\d+)\] (\S+)", prompt, re.M)
        reply = json.dumps({"choices": [int(n) for n, w in opts if w.lower().rstrip("s") in q]})
        meter.record(stage, Reply(reply))
        return reply
    if stage == "study_check":
        reply = CHECK_REPLY.get("fixed") or fake_check(prompt)
        meter.record(stage, Reply(reply))
        return reply
    title = prompt.split("Topic: ", 1)[1].split("\n", 1)[0].split(" (part")[0]
    s1, s2 = SECTIONS.get(title, ["Nothing.", "Nothing."])
    reply = json.dumps({
        "ideas": [{"point": s1, "page": 1}, {"point": "Bananas grow on purple elephants overnight", "page": 2}],
        "terms": [{"term": title, "meaning": s2, "page": "x"}, {"term": "", "meaning": "empty term is dropped"}],
        "quiz": [{"question": "What is stated?", "answer": s2, "page": 1},
                 {"question": "Who wrote Hamlet?", "answer": "Shakespeare in Stratford", "page": 1}]})
    meter.record(stage, Reply(reply))
    return reply


rag.ask = fake_ask
out = tmp / "study"
project.set_setting(folder, "study.scope=file:electronics.pdf")
g = study.build(folder, out_dir=out)
t0 = g["topics"][0]
check("one topic per section", [t["title"] for t in g["topics"]] == list(SECTIONS))
check("a point copied from the book is verified, with its quote and page",
      t0["ideas"][0]["verified"] and t0["ideas"][0]["quote"] and SECTIONS["Diodes"][0] in t0["ideas"][0]["quote"]
      and t0["ideas"][0]["page"] == 1, str(t0["ideas"][0]))
check("an invented point is NOT verified", not t0["ideas"][1]["verified"], str(t0["ideas"][1]))
check("the page cited is the quote's page, not the model's",
      g["topics"][2]["ideas"][0]["page"] == 3 and g["topics"][2]["ideas"][0]["model_page"] == 1)
check("items with missing fields are dropped", all(t["term"] for x in g["topics"] for t in x["terms"]))
check("a quiz question whose answer is not in the book is dropped",
      all(len(t["quiz"]) == 1 for t in g["topics"]) and g["stats"]["quiz_dropped"] == 4, str(g["stats"]))
check("stats count what was not verified", g["stats"]["not_verified"] == 4 and g["stats"]["made"] == 4, str(g["stats"]))
check("tokens are counted, writing and checking", g["stats"]["tokens"]["by_stage"]["study"]["calls"] == 4
      and g["stats"]["tokens"]["by_stage"]["study_check"]["calls"] > 0, str(g["stats"]["tokens"]))
check("the model, not the similarity score, decides: a close but wrong sentence is not enough",
      all(i["verified"] == (SECTIONS[t["title"]][0] in i["point"]) for t in g["topics"] for i in t["ideas"]))
md = (out / "guide.html").read_text(encoding="utf-8")
check("guide.html has the path, quotes, flags and quiz answers behind a click",
      all(w in md for w in ("<h2>Path</h2>", "From the book", "NOT VERIFIED", "it does not state this", "Check yourself",
                            "<details><summary>Show answer", "p. 1", "href='#t1'")) and not (out / "guide.md").exists())
check("text from the book and the model is escaped in the HTML",
      "<b>&lt;x&gt;</b>" not in study.to_html({**g, "project": "<x>"}) and "Study guide: &lt;x&gt;" in study.to_html({**g, "project": "<x>"}))
check("guide.json is written for the tutor", json.loads((out / "guide.json").read_text())["topics"][0]["key"])
check("the guide is outside the project folder, so it is never indexed as a document",
      folder not in (out / "guide.html").parents)

n = len(calls)
CHECK_REPLY["fixed"] = "not json at all"
bad = study.check(next(iter(__import__("library").open_library(str(folder)).indexes.values())), "electronics.pdf",
                  [1, 1], {"ideas": [{"point": SECTIONS["Diodes"][0], "model_page": 1}], "terms": [], "quiz": []})
check("an unreadable check reply counts as not verified", not bad["ideas"][0]["verified"])
CHECK_REPLY.clear()
n = len(calls)
old_check = study.CHECK_VERSION
study.CHECK_VERSION = old_check + 1   # as if the check changed after the guide was built
g_re = study.build(folder, out_dir=out)
new_calls = calls[n:]
check("a changed check re-checks stored topics without writing them again",
      "study" not in new_calls and "study_check" in new_calls and g_re["stats"]["rechecked"] == 4
      and g_re["stats"]["made"] == 0, f"{g_re['stats']} {set(new_calls)}")
check("re-checking gives the same result", g_re["stats"]["not_verified"] == g["stats"]["not_verified"]
      and g_re["stats"]["quiz"] == g["stats"]["quiz"], str(g_re["stats"]))
n = len(calls)
g2 = study.build(folder, out_dir=out)
check("unchanged topics are not sent to the model again", len(calls) == n and g2["stats"]["reused"] == 4
      and g2["stats"]["made"] == 0, f"{len(calls) - n} calls")
project.add(folder, [str(src / "bookmarked.pdf")])
check("scope file: only that file is in the guide", {t["file"] for t in g2["topics"]} == {"electronics.pdf"})
project.set_setting(folder, "study.scope=project")
g3 = study.build(folder, out_dir=out)
check("scope project: every document, and only the new one is written",
      {t["file"] for t in g3["topics"]} == {"electronics.pdf", "bookmarked.pdf"} and g3["stats"]["made"] == 4
      and g3["stats"]["reused"] == 4, str(g3["stats"]))
check("--file overrides the setting", [p.name for p in study.scope_files(folder, "bookmarked.pdf")] == ["bookmarked.pdf"])

# ---- check version 3: what can and cannot be evidence
rep = {"semiconductor electronics: materials, devices and simple circuits", "yathiraj.c.s page #"}
for text, want in [
        ("Semiconductor Electronics: Materials, Devices And Simple Circuits Yathiraj.C.S Page 14", "header"),
        ("Semiconductor Electronics: Materials, Devices And Simple Circuits Yathiraj.C.S Page 1 Chapter - 14 Semiconductor Electronics", "heading"),
        ("31. Explain the use of Zener diode as a voltage regulator. (July-17 (3m))", "question"),
        ("12. Name the semiconductor device that can be used as a voltage regulator.", "question"),
        ("2. What is a semiconductor? Give the types of semiconductor.", "question"),
        ("Why does the current rise so sharply?", "question"),
        ("Draw the input and output waveforms. [5 Marks]", "question"),
        ("Applications of Photodiodes", "heading"),
        ("A NOT gate inverts its input.", None),
        ("3. When pentavalent is added to the tetravalent, it replaces one of the tetravalent elements.", None),
        ("Logic gates: It is a digital circuit which makes logic decisions.", None),
        ("Distinguish Between n-type and p-type Semiconductor | (1) n-type Semiconductor: Electrons are the majority carriers", None),
        ("Semiconductor Electronics: Materials, Devices And Simple Circuits Yathiraj.C.S Page 6 Under reverse bias the depletion region widens.", None)]:
    got = study.not_evidence(text, rep)
    check(f"evidence rule: {want or 'a fact'}: {text[:50]}", got == want, f"got {got}")
check("running headers repeat on 30% of pages (digits ignored), body lines do not",
      study.repeated_lines({p: f"Notes header\nPage {p}\nLine {p} of the body {'x' * p}" for p in range(10)})
      == {"notes header", "page #"})
idx = next(iter(__import__("library").open_library(str(folder)).indexes.values()))
found = study.support(idx, "electronics.pdf", [1, 4], ["Electronics notes running header"])[0]
check("a running header is never offered as evidence, nor shown at the start of a quote",
      found and all("running header" not in f["quote"] for f in found), str(found))
check("trimming a header keeps the rest word for word",
      study.trim_headers("Notes header Page 12 Page 3 Diodes conduct one way.", {"notes header", "page #"}) == "Diodes conduct one way.")

# ---- question banks
BANK = """[page 9]
Book title running header
Questions
1. Define rectifier. Explain half-wave rectifier.
2. What is a diode? Give its symbol. (March-14
(3m))
3. Draw the I-V characteristics of a zener diode and explain
its working as a voltage regulator. (July-15 (5m))
Truth table
0 1
4. What is the knee voltage of silicon? (M.Q.P-I (1m))
5. Explain the use of a bridge rectifier.
6. Which gate inverts its input?
"""
qs = study.question_bank(BANK, {"book title running header"})
check("a numbered question list is a question bank, wrapped questions joined, word for word",
      qs is not None and len(qs) == 6 and qs[1] == "2. What is a diode? Give its symbol. (March-14 (3m))"
      and qs[2].endswith("as a voltage regulator. (July-15 (5m))"), str(qs))
check("ordinary text is not a question bank",
      study.question_bank("[page 1]\n" + "\n".join(sum(SECTIONS.values(), []) * 3)) is None
      and study.question_bank("1. First step of a procedure is long enough.\n2. Second step.\n" + "Body text. " * 100) is None)
check("a question is searched without its number and exam marks",
      study._ask_form("22. Give three differences. (July-14 (3m), March-19 (2m))") == "Give three differences."
      and study._ask_form("4. What is the knee voltage of silicon? (M.Q.P-I (1m))") == "What is the knee voltage of silicon?")
SPACED = "\n".join(f"{n} . What is term number {n} in this chapter?" for n in range(1, 7))
check("question numbers written with a space before the period ('4 . How is ...') are found",
      study.question_bank(SPACED) is not None and len(study.question_bank(SPACED)) == 6
      and study._ask_form("4 . How is efficiency defined?") == "How is efficiency defined?"
      and study.not_evidence("6 . Who sets policies in OSs?") == "question")
BANK_T = {"text": "[page 54]\n14 . What scheduling algorithm prioritizes the shortest remaining time?\n"
          "a. first come, first served (FCFS)\nc. shortest remaining processing time (SRPT)\nd. priority scheduling"}
skip = study.bank_skip(BANK_T)
check("a multiple-choice option of the question bank is not evidence; the chapter's own sentence is",
      skip("c. shortest remaining processing time (SRPT)") and skip("shortest remaining processing time (SRPT)")
      and not skip("In SRPT, the processor is reallocated to a newer ready job with a shorter remaining time."))
asked_q = []
real_answer = rag.answer_question


skip_seen = []


def fake_answer(index, q, extra_context=None):
    asked_q.append(q)
    skip_seen.append(getattr(index, "skip_unit", None))
    meter.reset()   # like the real one
    if "knee" in q:
        u = next(u for u in index.all_units if "knee voltage" in u["text"])
        return {"status": "answered", "answer": u["text"], "evidence": [{"file": "electronics.pdf", "page": 1}]}
    if "bridge" in q:   # the search returns the question itself: does not count
        return {"status": "answered", "answer": "5. Explain the use of a bridge rectifier.", "evidence": [{"file": "electronics.pdf", "page": 9}]}
    return {"status": "unsure", "answer": None, "evidence": []}


rag.answer_question = fake_answer
meter.reset()
meter.record("study", Reply("{}"))
web_asked = []
real_web = study.web_answer


def fake_web(question, about):
    web_asked.append(question)
    if "diode" in question:
        return {"query": question + " physics", "answer": "A diode conducts in one direction [1].",
                "sources": [{"title": "Diode - Example", "url": "https://example.org/diode?a=1&b=<2>"}]}
    return {"query": question, "answer": None, "sources": [], "error": "the web search found no pages"}


study.web_answer = fake_web
got = study.answer_bank(idx, "electronics.pdf", {"title": "Questions", "questions": qs}, web=True,
                        path=folder / "electronics.pdf")
rag.answer_question = real_answer
study.web_answer = real_web
pr = got["practice"]
check("every bank question is asked once, searched without its marks",
      len(asked_q) == 6 and "What is the knee voltage of silicon?" in asked_q, str(asked_q))
check("a question the book answers gets the book's sentence and page",
      pr[3]["verified"] and "0.7 volts" in pr[3]["quote"] and pr[3]["page"] == 1, str(pr[3]))
check("an answer that is one of the questions does not count", not pr[4]["verified"], str(pr[4]))
check("the book search leaves out exam questions, headers and headings, and the filter is removed after",
      all(skip_seen) and skip_seen[0]("5. Explain the use of a bridge rectifier.") and skip_seen[0]("Why is it so?")
      and not skip_seen[0]("A diode lets current flow in one direction only.") and not hasattr(idx, "skip_unit"))
check("each unanswered question says why", pr[0]["why"] == "no_text_answer" and pr[4]["why"] == "only_a_question"
      and pr[3]["why"] is None, str([q["why"] for q in pr]))
check("only unanswered questions go to the web, without number or marks",
      len(web_asked) == 5 and "What is the knee voltage of silicon?" not in web_asked
      and "What is a diode? Give its symbol." in web_asked, str(web_asked))
check("a web answer is kept with its query and links", pr[1]["web"]["answer"].startswith("A diode")
      and pr[1]["web"]["sources"][0]["url"].startswith("https://") and "web" not in pr[3], str(pr[1]))
check("a question the book does not answer is kept, marked unanswered", not pr[0]["verified"] and pr[0]["question"] == qs[0])
check("answering the bank keeps the build's token count", meter.snapshot()["by_stage"].get("study", {}).get("calls") == 1,
      str(meter.snapshot()))
gq = {"project": "P", "built": "now", "chat_model": "m", "stats": study.stats([{"ideas": [], "terms": [], "quiz": [], **got}]),
      "topics": [{"title": "Questions", "titles": ["Questions"], "file": "electronics.pdf", "pages": [9, 9],
                  "kind": "question_bank", **got}]}
mdq = study.to_html(gq)
check("guide.html shows the book's questions with the book's answers or 'does not answer'",
      "2. What is a diode? Give its symbol. (March-14 (3m))" in mdq and "From the book, p. 1" in mdq
      and "found only exam questions" in mdq and "6 practice questions from the book (1 answered" in mdq, mdq[:600])
check("a web answer is shown as NOT VERIFIED with escaped links; a failed one says so",
      "From the web <span class='flag'>NOT VERIFIED</span>" in mdq and "b=&lt;2&gt;" in mdq and "b=<2>" not in mdq
      and "2 from the web" in mdq and "The web search found no answer either" in mdq)
# ---- fuller answers: whole tables, the book's section, broken table text
TWO = """Truth table
Truth table | A: 0; B: 0; 1
Truth table | A: 0; B: 1; 0
Truth table | A: 1; B: 0; 0
Truth table | A: 1; B: 1; 0
Truth table | A: 0; B: 0; 1
Truth table | A: 0; B: 1; 1
Truth table | A: 1; B: 0; 1
Truth table | A: 1; B: 1; 0
Other | A: 0; A.B: 0
Text line"""
check("a table-row answer gets its whole table, and two tables in a row are kept apart",
      study.whole_table(TWO, "Truth table | A: 1; B: 0; 1") == TWO.splitlines()[5:9]
      and study.whole_table(TWO, "Truth table | A: 0; B: 1; 0") == TWO.splitlines()[1:5]
      and study.whole_table(TWO, "Other | A: 0; A.B: 0") is None and study.whole_table(TWO, "Text line") is None)
check("text the PDF reader ran together (symbols, table cells) is not evidence",
      study.not_evidence("Symbol Truth table A 0 1 1 0 Truth table A B A+B 0 0 0 0 1 1 1 0 1 1 1 1") == "broken"
      and study.not_evidence("A B A\u0305 output of the gate is high") == "broken"
      and study.not_evidence("Truth table | A: 0; B: 0; 1") is None)
check("long questions are told apart (explain/describe, 3+ marks)",
      study.is_long_question("5. Explain the use of a bridge rectifier.") and study.is_long_question("Name it. (March-14 (3m))")
      and not study.is_long_question("4. What is the knee voltage of silicon? (M.Q.P-I (1m))"))
_, secs = study.book_sections(folder / "electronics.pdf")
check("the book's sections are found at the finest heading level, each with its start page",
      [x["title"] for x in secs if x["title"] != "Introduction"] == list(SECTIONS)
      and secs[-1]["text"].startswith("[page 4]"), str([(x["title"], x["text"][:12]) for x in secs]))
bridge = pr[4]
bs = (bridge.get("sections") or [{}])[0]
check("a long question gets the book's section, chosen by the model, word for word with its pages",
      len(bridge["sections"]) == 1 and bs["title"] == "Rectifiers" and "bridge rectifier uses four diodes" in bs["text"]
      and bs["pages"] == [2, 2] and "[page" not in bs["text"], str(bridge.get("sections")))
check("a short question the book search could not answer still gets its section",
      not pr[1]["verified"] and [x["title"] for x in pr[1]["sections"]] == ["Diodes"], str(pr[1].get("sections")))
check("a short question answered by a sentence gets no section, nor a table when the answer is not a table row",
      "sections" not in pr[3] and pr[3].get("table") is None)
CHECK_REPLY_SEC = {"r": '{"choices": [4, "2", 2, 9, "x", 1, 3]}'}
real_ask = rag.ask
rag.ask = lambda prompt, stage="chat": CHECK_REPLY_SEC["r"]
many = study.pick_sections("Explain diodes and transistors", secs)
CHECK_REPLY_SEC["r"] = '{"choice": 2}'
one = study.pick_sections("q", secs)
CHECK_REPLY_SEC["r"] = "no json"
none = study.pick_sections("q", secs)
rag.ask = real_ask
check("several sections can be chosen: at most 3, valid and unique, in the book's order; bad replies give none",
      many == [1, 2, 4] and one == [2] and none == [], f"{many} {one} {none}")
mdq2 = study.to_html({**gq, "topics": [{**gq["topics"][0], "practice": pr + [{**pr[3], "table": TWO.splitlines()[1:5],
                                                                             "sections": [bs, bs]}]}]})
check("guide.html shows the whole table and the section",
      "The whole table (Truth table)" in mdq2 and "<td>1</td>" in mdq2 and "The book's section: Rectifiers, p. 2" in mdq2
      and "Show the book's sections on this" in mdq2 and mdq2.count("The book's section: Rectifiers") >= 3)
tq = {"practice": [{"verified": False, "asked": "a", "web": {"answer": None, "sources": [], "error": "TimeoutError"}},
                   {"verified": False, "asked": "b", "web": {"answer": None, "sources": [{"url": "u"}], "error": "do not answer"}},
                   {"verified": False, "asked": "c", "web": {"answer": "yes", "sources": [{"url": "u"}]}},
                   {"verified": True, "asked": "d"}]}
web_asked.clear()
study.web_answer = fake_web
old_web, study.WEB = study.WEB, True
n_retry = study.retry_web(idx, tq)
study.WEB = False
n_off = study.retry_web(idx, {"practice": [dict(tq["practice"][0], web={"answer": None, "sources": []})]})
study.WEB = old_web
study.web_answer = real_web
check("a rebuild searches the web again only where the search failed (not where pages did not answer)",
      n_retry == 1 and web_asked == ["a"] and "web" in tq["practice"][0] and n_off == 0, f"{n_retry} {web_asked} {n_off}")
check("a question-bank topic has its own key, so only it is redone",
      study._key("f", {"title": "Q", "text": "x"}) != study._key("f", {"title": "Q", "text": "x", "kind": "question_bank"}))

# ---- web answers: their pages are added to the collection automatically (config.AUTO_WEB)
import config  # noqa: E402
import sources  # noqa: E402
calls = []
real_add, real_quote = sources.add_found_pages, sources.quote_from_pages
sources.add_found_pages = lambda f, urls, why, limit=3: calls.append((urls, why, limit)) or [f / "web" / "example.org-diode.md"]
sources.quote_from_pages = lambda paths, q: {"quote": "A diode conducts one way.", "file": "example.org-diode.md",
                                             "url": "https://example.org/diode", "fetched": "2026-12-06"}
wq = {"asked": "What does a diode do?", "verified": False,
      "web": {"answer": "One direction [1].", "sources": [{"url": "https://example.org/diode"}]}}
config.AUTO_WEB = True
check("a web answer without pages needs them", study.needs_pages(wq))
study.add_web_pages(wq, None)
check("no folder: nothing is added", calls == [] and "web_quote" not in wq)
study.add_web_pages(wq, folder)
check("the pages are added, marked with the question, and quoted word for word",
      calls == [(["https://example.org/diode"], "study guide: What does a diode do?", config.AUTO_WEB_PAGES)]
      and wq["web_pages"] == ["web/example.org-diode.md"] and wq["web_quote"]["quote"] == "A diode conducts one way.", str(wq))
check("once added, a rebuild does not add them again", not study.needs_pages(wq))
html = study._web_quote_html(wq["web_quote"])
check("the HTML labels the quote as a web page, not the book, with its link and date",
      "WEB, NOT THE BOOK" in html and "https://example.org/diode" in html and "2026-12-06" in html, html)
config.AUTO_WEB = False
check("with AUTO_WEB off nothing is needed", not study.needs_pages({k: v for k, v in wq.items() if k != "web_quote"}))
config.AUTO_WEB = True
sources.add_found_pages, sources.quote_from_pages = real_add, real_quote

real_aq = rag.answer_question
page = folder / "web" / "example.org-led.md"
page.parent.mkdir(exist_ok=True)
page.write_text("---\nsource_url: https://example.org/led\ntitle: LED\nfetched: 2026-12-06\n---\n\n"
                "An LED gives off light when current flows forward through it.\n", encoding="utf-8")
seen = []
rag.answer_question = lambda index, q, extra_context=None: seen.append(len(index.chunks)) or {
    "status": "answered", "answer": index.chunks[0].page_content.strip().splitlines()[-1],
    "evidence": [{"file": "example.org-led.md", "url": "https://example.org/led", "fetched": "2026-12-06"}]}
got = sources.quote_from_pages([page], "What does an LED do?")
check("quote_from_pages searches only the added pages and returns the quote with its address",
      seen and got and got["url"] == "https://example.org/led" and "LED gives off light" in got["quote"], str(got))
rag.answer_question = lambda index, q, extra_context=None: {
    "status": "answered", "answer": '| * [v](https://w.org/T) * [t](https://w.org/TT) * [e](https://w.org/E) [LED](https://w.org/L) |',
    "evidence": [{"file": "example.org-led.md", "url": "https://example.org/led", "fetched": "2026-12-06"}]}
check("a navigation box picked as the answer is not a quote", sources.quote_from_pages([page], "What is an LED?") is None)
rag.answer_question = lambda index, q, extra_context=None: {"status": "unsure", "answer": None, "evidence": []}
check("quote_from_pages returns None when the pages do not answer", sources.quote_from_pages([page], "x") is None)
rag.answer_question = real_aq

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
