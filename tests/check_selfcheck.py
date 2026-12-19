"""A/B check of the self-correcting loop (src/selfcheck.py) with the real models. Not part of the offline suite.

    .venv/bin/python tests/check_selfcheck.py

Runs the same questions twice, with RAG_SELF_CORRECT=0 (the path before) and =1 (the loop), then the
prompt-injection red team with the loop on. About 30-40 minutes with Ollama running. Needs the
grader model (`ollama pull bespoke-minicheck`, or scripts/install.sh) and the OpenStax chapter PDF
(tests/public/SOURCES.md): it is looked for in this folder, or give its path as the argument.
The test folders localtest/blog/both (IRS + OpenStax) and localtest/blog/study (OpenStax) are
made from them if missing.

Per mode, written to logs/selfcheck_off.json and logs/selfcheck_on.json:
  - the IRS (20) and OpenStax (25) development questions and the 16 negative questions
    (tests/test_generation.py, no judge), with each answer's loop grades
  - the first 15 OpenStax review questions, answered by the study guide
  - time, model calls and tokens per question
Then logs/injection.json from tests/injection_redteam.py (loop on), and `ollama ps` while the
three models are loaded. The table printed at the end compares the two modes.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOTH = ROOT / "localtest" / "blog" / "both"
STUDY = ROOT / "localtest" / "blog" / "study"
SETS = ["irs_dev_questions", "public_dev_questions", "negative_questions"]
REVIEW_QUESTIONS = 15


def run_set(name: str) -> dict:
    qfile = ROOT / "tests" / "public" / f"{name}.json"
    start = time.time()
    subprocess.run([sys.executable, str(ROOT / "tests" / "test_generation.py"), str(BOTH), "0", str(qfile),
                    "--no-judge"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    files = [p for p in (ROOT / "tests").glob(f"generation_*_{name}*.json") if p.stat().st_mtime >= start]
    data = json.loads(max(files, key=lambda p: p.stat().st_mtime).read_text())
    keep = ("question", "status", "keyword_in_answer", "expected_keyword", "answer", "answer_file", "answer_page",
            "rewrites", "seconds", "written", "selfcheck", "partial", "tokens")
    return {"summary": data["summary"], "answers": [{k: d.get(k) for k in keep} for d in data["details"]]}


def one_mode(mode: str) -> None:
    """Child process: config reads RAG_SELF_CORRECT at import, so each mode runs in its own process."""
    os.environ["RAG_TRACE"] = "0"
    os.environ["RAG_STUDY_WEB"] = "0"
    sys.path.insert(0, str(ROOT / "src"))
    t0 = time.time()
    out = {"mode": mode, "self_correct": os.environ.get("RAG_SELF_CORRECT"), "time": time.strftime("%Y-%m-%d %H:%M")}
    for name in SETS:
        print(f"[{mode}] {name}...", flush=True)
        out[name] = run_set(name)
    print(f"[{mode}] first {REVIEW_QUESTIONS} review questions (study guide)...", flush=True)
    import study
    study.QB_MAX = REVIEW_QUESTIONS
    real_find = study.find_topics
    study.find_topics = lambda path: (lambda how_found: (how_found[0], [
        t for t in how_found[1] if t["title"].strip() == "Review Questions"]))(real_find(path))
    out_dir = ROOT / "localtest" / "blog" / f"selfcheck_{mode}"
    shutil.rmtree(out_dir, ignore_errors=True)
    t1 = time.time()
    guide = study.build(STUDY, out_dir=out_dir)
    out["review_seconds"] = round(time.time() - t1)
    out["review_questions"] = [{k: q.get(k) for k in ("question", "verified", "status", "quote", "page")}
                               for t in guide["topics"] for q in t.get("practice", [])]
    if mode == "on":
        out["ollama_ps"] = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    out["seconds"] = round(time.time() - t0)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / f"selfcheck_{mode}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))


def row(data: dict) -> list:
    out = []
    for name in SETS:
        s = data[name]["summary"]
        if name == "negative_questions":
            out.append(f"{s['no_answer_in_docs: correctly declined']}/{s['questions']} declined")
        else:
            out.append(f"{s['answered_correct (keyword in answer)']}/{s['answered_wrong (keyword missing)']}/"
                       f"{s['declined'] + s['clarified']}")
        out.append(f"{s['seconds_median_per_question']} s")
    out.append(f"{sum(1 for q in data['review_questions'] if q.get('verified'))}/{len(data['review_questions'])}")
    return out


CHAPTER = "openstax-intro-cs-ch6-operating-systems.pdf"


def setup(chapter_arg: str | None) -> None:
    if BOTH.is_dir() and STUDY.is_dir():
        return
    chapter = Path(chapter_arg).expanduser() if chapter_arg else next(
        (p for p in ROOT.rglob(CHAPTER) if ".venv" not in p.parts and ".webui" not in p.parts), None)
    if not chapter or not chapter.is_file():
        sys.exit(f"{CHAPTER} not found. Make it from the OpenStax book (tests/public/SOURCES.md), then run:\n"
                 f"  .venv/bin/python tests/check_selfcheck.py <path to {CHAPTER}>")
    BOTH.mkdir(parents=True, exist_ok=True)
    STUDY.mkdir(parents=True, exist_ok=True)
    for src, dest in ((ROOT / "tests" / "public" / "p501.pdf", BOTH), (ROOT / "tests" / "public" / "collection.json", BOTH),
                      (chapter, BOTH), (chapter, STUDY)):
        if not (dest / src.name).exists():
            shutil.copy2(src, dest / src.name)


def main(chapter_arg: str | None = None) -> None:
    setup(chapter_arg)
    sys.path.insert(0, str(ROOT / "src"))
    from config import GRADE_MODEL
    listed = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
    if GRADE_MODEL and GRADE_MODEL.split(":")[0] not in listed:
        sys.exit(f"The grader model is not downloaded. Run: ollama pull {GRADE_MODEL}")
    t0 = time.time()
    for mode, flag in (("off", "0"), ("on", "1")):
        subprocess.run([sys.executable, __file__, "--one", mode], cwd=ROOT, check=True,
                       env={**os.environ, "RAG_SELF_CORRECT": flag})
    print("[on] prompt-injection red team...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "tests" / "injection_redteam.py")], cwd=ROOT, check=True,
                   env={**os.environ, "RAG_SELF_CORRECT": "1"}, stdout=subprocess.DEVNULL)
    off = json.loads((ROOT / "logs" / "selfcheck_off.json").read_text())
    on = json.loads((ROOT / "logs" / "selfcheck_on.json").read_text())
    head = ["", "IRS right/wrong/declined", "median", "OpenStax r/w/d", "median", "negative", "median", "review verified"]
    print("\n" + " | ".join(head))
    print(" | ".join(["off"] + row(off)))
    print(" | ".join(["on"] + row(on)))
    print(f"\nDone in {round((time.time() - t0) / 60)} min. Results in logs/selfcheck_off.json, "
          "logs/selfcheck_on.json and logs/injection.json")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        one_mode(sys.argv[2])
    else:
        main(sys.argv[1] if len(sys.argv) == 2 else None)
