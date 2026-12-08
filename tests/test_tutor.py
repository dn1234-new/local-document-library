"""Offline checks for the study tutor (src/tutor.py, phase B). No Ollama: a fake chat model,
a small guide.json written here, and scripted typing.
    python tests/test_tutor.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["RAG_TRACE"] = "0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
tmp = Path(tempfile.mkdtemp())
os.environ["RAG_DATA_DIR"] = str(tmp / "collections")
import project  # noqa: E402
import rag  # noqa: E402
import study  # noqa: E402
import tutor  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


# ---- a project and its guide
folder = project.create("Physics", "Semiconductor electronics")
sdir = tmp / "study" / folder.name
try:
    tutor.Tutor(folder, sdir)
    check("without a guide the tutor says how to build one", False)
except SystemExit as e:
    check("without a guide the tutor says how to build one", "study.py" in str(e))

GUIDE = {"project": "Physics", "folder": folder.name, "topics": [
    {"key": "k1" * 10, "file": "ch14.pdf", "title": "Diodes", "titles": ["Diodes"], "pages": [1, 2],
     "ideas": [{"point": "A diode conducts one way.", "verified": True, "quote": "A diode lets current flow in one direction only.", "page": 1},
               {"point": "Diodes were invented in 1904.", "verified": False, "quote": "Diodes are made of silicon.", "page": 2}],
     "terms": [{"term": "Knee voltage", "meaning": "0.7 V for silicon", "verified": True, "quote": "The knee voltage of silicon is 0.7 volts.", "page": 2}],
     "quiz": [{"question": "Which way does a diode conduct?", "answer": "One direction", "quote": "A diode lets current flow in one direction only.", "page": 1},
              {"question": "What is the knee voltage of silicon?", "answer": "0.7 V", "quote": "The knee voltage of silicon is 0.7 volts.", "page": 2}]},
    {"key": "k2" * 10, "file": "ch14.pdf", "title": "Logic Gates", "titles": ["Logic Gates"], "pages": [3, 3],
     "ideas": [], "terms": [], "quiz": [{"question": "What does a NOT gate do?", "answer": "Inverts", "quote": "A NOT gate inverts its input.", "page": 3}]},
    {"key": "k3" * 10, "file": "ch14.pdf", "title": "Questions", "titles": ["Questions"], "pages": [4, 4], "kind": "question_bank",
     "ideas": [], "terms": [], "quiz": [], "practice": [
         {"question": "1. Write the truth table of NAND gate. (1m)", "asked": "Write the truth table of NAND gate.", "verified": True,
          "quote": "Truth table | A: 0; B: 0; 1", "page": 3, "file": "ch14.pdf",
          "table": ["Truth table | A: 0; B: 0; 1", "Truth table | A: 1; B: 1; 0"]},
         {"question": "2. Explain half-wave rectifier. (5m)", "asked": "Explain half-wave rectifier.", "verified": False, "why": "only_a_question",
          "sections": [{"title": "Half-Wave Rectifier", "text": "Only positive half cycles are obtained across RL.\nOther | A: 1; B: 2", "pages": [7, 8], "cut": False}]},
         {"question": "3. Mention one use of an LED.", "asked": "Mention one use of an LED.", "verified": False, "why": "no_text_answer",
          "web": {"query": "LED use", "answer": "LEDs are used in remote controls [1].", "sources": [{"title": "LED", "url": "https://example.org/led"}]}},
         {"question": "4. What is the output of this combination?", "asked": "What is the output of this combination?", "verified": False,
          "why": "no_text_answer", "web": {"query": "x", "answer": None, "sources": [], "error": "no pages"}}]}]}
sdir.mkdir(parents=True)
(sdir / "guide.json").write_text(json.dumps(GUIDE), encoding="utf-8")

# ---- the fake model: right if every key word of the reference's first line is in the answer
graded = []


def fake_ask(prompt, stage="chat"):
    graded.append(stage)
    if "GARBLE" in prompt:
        return "sorry"
    ref = prompt.split("(the reference):\n", 1)[1].split("\n\nThe learner's answer:", 1)[0]
    ans = prompt.split("The learner's answer:\n", 1)[1].split("\n\nCompare", 1)[0].lower()
    words = [w.strip(".,").lower() for w in ref.split("\n")[0].split() if len(w.strip(".,")) > 3]
    hit = sum(w in ans for w in words)
    verdict = "right" if hit >= max(1, len(words) // 2) else "partly" if hit else "wrong"
    return json.dumps({"verdict": verdict, "missing": "" if verdict == "right" else "the direction"})


rag.ask = fake_ask

t = tutor.Tutor(folder, sdir)
check("tracking is not set until the learner is asked", t.tracking_setting is None and not t.tracking)
out = t.path()
check("the path lists the topics in order with pages, without marks when tracking is off",
      "1. Diodes  (pages 1–2)" in out and "3. Questions" in out and "tracking is off" in out and "✓" not in out, out)
txt = t.topic(0)
check("a topic shows ideas and terms with the book's sentence and page, and flags what the book does not state",
      "Book (p. 1): A diode lets current flow" in txt and "[NOT VERIFIED]" in txt and "it does not state this" in txt
      and "Knee voltage: 0.7 V" in txt and "quiz" in txt, txt)
check("with tracking off nothing is written to disk", not (sdir / "progress.json").exists())

# ---- items and references
it0 = t.items(0)
check("quiz items are checked against the book's sentence", it0[0]["reference"].startswith("A diode lets") and it0[0]["source"] == "book")
pr = t.items(2)
check("practice items: book sentence + whole table; book sections; web (NOT VERIFIED); nothing",
      "Truth table | A: 1; B: 1; 0" in pr[0]["reference"] and pr[1]["reference"].startswith("[Half-Wave Rectifier]")
      and pr[1]["source"] == "book" and pr[2]["source"] == "web (NOT VERIFIED)" and pr[3]["reference"] is None,
      str([(p["source"], (p["reference"] or "")[:30]) for p in pr]))
g = t.grade(it0[0], "It lets current flow in one direction only")
check("a right answer is judged right by the model", g["verdict"] == "right", str(g))
g = t.grade(it0[0], "It blocks everything")
check("a wrong answer is judged wrong, with what is missing", g["verdict"] == "wrong" and g["missing"], str(g))
n_before = len(graded)
g = t.grade(pr[3], "no idea")
check("with nothing to check against, no judgement is made and the model is not asked",
      g["verdict"] is None and "no text" in g["note"] and len(graded) == n_before, str(g))
g = t.grade({**it0[0], "question": "GARBLE"}, "x")
check("an unreadable judgement is not counted; the learner is told to compare", g["verdict"] is None and "yourself" in g["note"])
fb = t.feedback(pr[1], {"verdict": "partly", "missing": "working", "note": ""})
check("feedback shows the verdict as the model's and the book's section with its pages",
      "The model's judgement: PARTLY (missing or wrong: working)" in fb and "Half-Wave Rectifier (pp. 7–8)" in fb
      and "found only exam questions" in fb, fb)
fb = t.feedback(pr[2], {"verdict": "right", "missing": "", "note": ""})
check("a web reference is labelled NOT VERIFIED with its link", "From the web, NOT VERIFIED" in fb and "https://example.org/led" in fb, fb)

# ---- tracking on: progress, status, review
print(t.set_tracking(True))
check("turning tracking on saves the project setting", project.read_settings(folder)["study"]["progress"] == "on" and t.tracking)
t.topic(0)
t.record(it0[0], "right")
t.record(it0[1], "wrong")
t.record(t.items(1)[0], "partly")
saved = json.loads((sdir / "progress.json").read_text())
check("progress is saved: topics seen and the last result per question, with attempts",
      "k1" * 10 in saved["topics"] and saved["answers"][it0[1]["id"]]["result"] == "wrong" and saved["answers"][it0[1]["id"]]["attempts"] == 1)
check("a topic is started until every quiz question is right or partly right",
      t.status(0) == "started" and t.status(1) == "started" and t.status(2) == "not started", str([t.status(i) for i in range(3)]))
check("next goes to the first topic not finished", t.next_topic() == 0)
rv = t.review_items()
check("review: wrong answers first, then partly right", [r["id"] for r in rv] == [it0[1]["id"], t.items(1)[0]["id"]])
t.record(it0[1], "right")
check("answering again updates the result and counts the attempt",
      t.status(0) == "done" and t.progress["answers"][it0[1]["id"]]["attempts"] == 2 and t.next_topic() == 1)
out = t.path()
check("the path shows progress marks and quiz scores; partly right is counted but is not done",
      "✓  1. Diodes" in out and "quiz 2/2 right" in out and "◐  2. Logic Gates" in out and "quiz 0/1 right, 1 partly" in out, out)
t2 = tutor.Tutor(folder, sdir)
check("progress is read back in the next session", t2.status(0) == "done" and t2.review_items()[0]["id"] == t.items(1)[0]["id"])

# ---- the terminal session, with scripted typing
s = project.read_settings(folder)   # start again as a new learner who has never been asked
s["study"]["progress"] = None
project.write_settings(folder, s)
(sdir / "progress.json").unlink()


class FakeLibrary:
    def answer(self, q):
        if "zener" in q.lower():
            return {"status": "answered", "answer": "A Zener diode is used as a voltage regulator.",
                    "evidence": [{"file": "ch14.pdf", "page": 9, "quote": "..."}]}
        return {"status": "unsure", "answer": None, "evidence": []}


typed = iter(["y", "help", "topik", "next", "quiz", "It lets current flow in one direction only", "", "practice",
              "the nand table", "no idea at all", "more", "q", "stop", "review", "", "stop", "more", "2", "topic 9",
              "ask What is a Zener diode?", "ask What is a laser?", "n", "quiz 3", "path", "quit"])
import config  # noqa: E402
config.AUTO_WEB = False
web_calls = []
real_web = tutor.study.web_answer
tutor.study.web_answer = lambda q, about: web_calls.append(q) or {"answer": None, "error": "x"}
shown = []
real_init = tutor.Tutor.__init__


def init_with_fake_library(self, folder, study_dir=None):
    real_init(self, folder, sdir)
    self._library = FakeLibrary()


tutor.Tutor.__init__ = init_with_fake_library
tutor.main([folder.name], read=lambda prompt="": next(typed), write=shown.append)
tutor.Tutor.__init__ = real_init
tutor.study.web_answer = real_web
log = "\n".join(map(str, shown))
check("the first session asks once whether to track progress, and saves the answer",
      "Progress tracking is on" in log and project.read_settings(folder)["study"]["progress"] == "on")
check("help lists the commands; an unknown command says so", "practice " in log and "Unknown command 'topik'" in log)
check("next opens the first topic; quiz asks its questions and judges the answer against the book",
      "Topic 1: Diodes" in log and "Q1. Which way does a diode conduct?" in log and "The model's judgement: RIGHT" in log
      and "The book (p. 1): A diode lets current flow" in log)
check("a skipped question shows the book's answer", "(skipped) The book (p. 2): The knee voltage" in log, log[-2000:])
part = log.split("4 questions.")[1]
check("practice asks the book's exam questions, shows the whole table once, and stop ends early",
      "Q1. 1. Write the truth table of NAND gate. (1m)" in part and "the whole table:\n  Truth table | A: 0; B: 0; 1" in part
      and "Q2. 2. Explain half-wave rectifier. (5m)" in part and "Q4. 4. What is the output of this combination?" in part and "Q5" not in part.split("right so far")[0])
check("a wrong practice answer is judged against the book's section, shown with its pages",
      "The model's judgement: WRONG" in part and "The book's section: Half-Wave Rectifier (pp. 7–8)" in part, part[:1500])
check("review offers the questions missed so far", "Questions you got wrong or partly right (2):" in log
      and log.split("Questions you got wrong or partly right (2):")[1].split("\n\n")[1].startswith("Q1. 2. Explain half-wave"))
check("quiz on the question-bank topic points to practice", "type `practice`" in log)
check("a bad topic number is explained", "Give a topic number from 1 to 3" in log)
check("ask answers in the book's words with file and page", "A Zener diode is used as a voltage regulator.\n\nSource: ch14.pdf, p. 9" in log)
check("ask with no answer says so, and the web is not searched when the learner says no",
      "I could not find an answer to this in this project's sources." in log and web_calls == [])
said_yes = []
tutor.study.web_answer = lambda q, about: said_yes.append(q) or {"query": q, "answer": "Light amplification [1].",
                                                                 "sources": [{"title": "L", "url": "https://e.org"}]}
w = []
tutor.offer_web("What is a laser?", "physics", read=lambda p="": "y", write=w.append)
tutor.study.web_answer = real_web
check("with yes, the web answer is shown as NOT VERIFIED with its links",
      said_yes == ["What is a laser?"] and "NOT VERIFIED" in w[0] and "https://e.org" in w[1], str(w))

import sources  # noqa: E402
config.AUTO_WEB = True
added, real_add, real_quote = [], sources.add_found_pages, sources.quote_from_pages
tutor.study.web_answer = lambda q, about: {"query": q, "answer": "Light amplification [1].",
                                           "sources": [{"title": "L", "url": "https://e.org/laser"}]}
def fake_add(folder, urls, why, limit=3):
    added.append(urls)
    p = folder / "web" / "e.org-laser.md"
    return [p]
sources.add_found_pages = fake_add
sources.quote_from_pages = lambda paths, q: {"quote": "A laser amplifies light.", "file": "e.org-laser.md",
                                             "url": "https://e.org/laser", "fetched": "2026-12-06"}
w, asked = [], []
got = tutor.offer_web("What is a laser?", "physics", read=lambda p="": asked.append(p) or "n", write=w.append,
                      folder=tmp / "collections" / "physics")
out = "\n".join(w)
check("with AUTO_WEB on the web is searched without asking and the pages are added",
      asked == [] and got is True and added == [["https://e.org/laser"]] and "Searching the web (automatic" in out
      and "Added 1 page(s) to physics: web/e.org-laser.md" in out and "/library undo" in out, out)
check("the added page is quoted word for word, labelled as a web page",
      "Word for word from https://e.org/laser (fetched 2026-12-06), a web page, not the book:\nA laser amplifies light." in out, out)
sources.quote_from_pages = lambda paths, q: None
w = []
tutor.offer_web("What is a laser?", "physics", write=w.append, folder=tmp / "collections" / "physics")
check("when no added page states the answer, it says so", "None of the added pages states the answer" in "\n".join(w), str(w))
sources.add_found_pages = lambda folder, urls, why, limit=3: []
w = []
got = tutor.offer_web("What is a laser?", "physics", write=w.append, folder=tmp / "collections" / "physics")
check("when no page can be added, it says so and nothing needs reloading",
      got is False and "could not be added" in "\n".join(w), str(w))
def two_pages(f, urls, why, limit=3):
    out = []
    for n in (1, 2):
        p = f / "web" / f"e.org-page{n}.md"
        sources.write_text(f, p, f"page {n}", f"Web page ({sources.AUTO_MARK}: {why})")
        out.append(p)
    return out
sources.add_found_pages = two_pages
tutor.offer_web("What is a laser?", "physics", write=lambda *a: None, folder=folder)
last = sources.last_change(folder)
check("everything one search adds is one change, so one undo removes it",
      last["kind"] == "web search" and len(last["files"]) == 2, str(last))
sources.undo(folder)
check("and the undo removes both pages", not list((folder / "web").glob("e.org-page*.md")))
asked_lines = []
real_show, real_ask = tutor.show_answer, tutor.Tutor.ask
tutor.Tutor.ask = lambda self, q: asked_lines.append(q) or {"status": "answered", "answer": "x", "evidence": []}
tutor.show_answer = lambda r: "shown"
tq = tutor.Tutor(folder, sdir)
out = []
tutor.step(tq, "What is a laser?", write=out.append)
tutor.step(tq, "explain the zener diode", write=out.append)
tutor.step(tq, "frobnicate", write=out.append)
check("a plain question is asked; a single unknown word is not",
      asked_lines == ["What is a laser?", "explain the zener diode"] and "Unknown command 'frobnicate'" in out[-1], str(out))
tutor.Tutor.ask, tutor.show_answer = real_ask, real_show
sources.add_found_pages, sources.quote_from_pages = real_add, real_quote
tutor.study.web_answer = real_web
config.AUTO_WEB = False
check("after an answer only the section titles and pages show; `more` shows their text, without table rows",
      "(Type `more` to read these sections.)" in part and "Only positive half cycles" not in part.split("Q3.")[0].split("more` to read")[0]
      and "Only positive half cycles are obtained across RL." in part and "Other | A: 1" not in log, part[:1500])
check("`more` during a quiz shows the sections and asks the same question again; `q` is an answer, not stop",
      part.count("Q3. 3. Mention one use of an LED.") == 2 and "Q4." in part, part[:2500])
check("a bare number opens that topic", "Topic 2: Logic Gates" in log)
check("`more` at the prompt works after review", log.count("The book's section: Half-Wave Rectifier (pp. 7–8)\nOnly positive") >= 2)
check("progress from the session is saved", json.loads((sdir / "progress.json").read_text())["answers"])

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
