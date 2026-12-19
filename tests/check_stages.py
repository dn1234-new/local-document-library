"""Measure model per stage (src/models.py) and the parallel pools (src/workers.py) with the real models.
Not part of the offline suite. Run from the project root, with Ollama running:

    caffeinate -dims .venv/bin/python tests/check_stages.py [path to a big PDF for the reading test]

Before the run, let Ollama serve 4 requests at once and keep 4 models loaded (Mac app; undo with
`launchctl unsetenv ...` and a restart):
    launchctl setenv OLLAMA_NUM_PARALLEL 4
    launchctl setenv OLLAMA_MAX_LOADED_MODELS 4
    (quit Ollama from the menu bar and open it again)
    ollama pull qwen2.5:3b

Accuracy, three setups, each on the IRS (20), OpenStax (25) and negative (16) questions:
  single     every stage on qwen2.5:14b (today)
  standard   easy stages (rewrite, condense, web query, descriptions) on qwen2.5:3b
  graders3b  standard, and the relevance and usefulness grades also on qwen2.5:3b
Speed, on the standard setup:
  study      the first 15 OpenStax review questions, RAG_PARALLEL=1 vs auto (4 at once)
  reading    reading the PDF (text, tables, OCR), RAG_PARALLEL=1 vs auto (all performance cores)
Results: logs/stages_<setup>.json, and a table at the end. About 40 minutes. Needs the folders of
tests/check_selfcheck.py (made there if missing).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
import check_selfcheck as cs  # noqa: E402

SETS = ["irs_dev_questions", "public_dev_questions", "negative_questions"]
SETUPS = {
    "single": {"RAG_MODEL_PROFILE": "single"},
    "standard": {"RAG_MODEL_PROFILE": "standard"},
    "graders3b": {"RAG_MODEL_PROFILE": "standard",
                  "RAG_STAGE_MODELS": "grade_relevance=qwen2.5:3b,grade_useful=qwen2.5:3b"},
}


def child(kind: str, arg: str) -> None:
    os.environ["RAG_TRACE"] = "0"
    os.environ["RAG_STUDY_WEB"] = "0"
    import models
    out = {"kind": kind, "arg": arg, "plan": models.plan(), "parallel": os.environ.get("RAG_PARALLEL", "auto"),
           "time": time.strftime("%Y-%m-%d %H:%M")}
    t0 = time.time()
    if kind == "accuracy":
        for name in SETS:
            print(f"[{arg}] {name}...", flush=True)
            out[name] = cs.run_set(name)
    elif kind == "study":
        import study
        study.QB_MAX = cs.REVIEW_QUESTIONS
        real = study.find_topics
        study.find_topics = lambda path: (lambda h: (h[0], [t for t in h[1] if t["title"].strip() == "Review Questions"]))(real(path))
        out_dir = ROOT / "localtest" / "blog" / f"stages_study_{arg}"
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)
        guide = study.build(cs.STUDY, out_dir=out_dir)
        out["review_questions"] = [{k: q.get(k) for k in ("question", "verified", "status", "page")}
                                   for t in guide["topics"] for q in t.get("practice", [])]
    elif kind == "reading":
        import loader
        pieces, entry = loader.load_file(Path(arg))
        out["entry"] = entry
    out["seconds"] = round(time.time() - t0, 1)
    out["ollama_ps"] = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    label = os.environ["STAGES_LABEL"]
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / f"stages_{label}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))


def run(label: str, kind: str, arg: str, env: dict) -> dict:
    subprocess.run([sys.executable, __file__, "--child", kind, arg], cwd=ROOT, check=True,
                   env={**os.environ, **env, "STAGES_LABEL": label})
    return json.loads((ROOT / "logs" / f"stages_{label}.json").read_text())


def main(big_pdf: str | None) -> None:
    cs.setup(None)
    import models
    missing = [m for m in ("qwen2.5:3b", "qwen2.5:14b", "bespoke-minicheck") if m not in (models.installed() or {})]
    if missing:
        sys.exit("Not downloaded: " + ", ".join(missing) + ". Run: " + "; ".join(f"ollama pull {m}" for m in missing))
    par, loaded = models.ollama_setting("OLLAMA_NUM_PARALLEL"), models.ollama_setting("OLLAMA_MAX_LOADED_MODELS")
    if par != "4" or loaded != "4":
        sys.exit(f"Ollama settings now: OLLAMA_NUM_PARALLEL={par}, OLLAMA_MAX_LOADED_MODELS={loaded}. "
                 "Set both to 4 as the top of this file says, restart Ollama, then run again.")
    pdf = Path(big_pdf).expanduser() if big_pdf else next(cs.STUDY.glob("*.pdf"))
    t0 = time.time()
    res = {}
    for name, env in SETUPS.items():
        res[name] = run(name, "accuracy", name, {**env, "RAG_PARALLEL": "auto"})
    for p in ("1", "auto"):
        res[f"study_{p}"] = run(f"study_{p}", "study", p, {"RAG_MODEL_PROFILE": "standard", "RAG_PARALLEL": p})
        res[f"reading_{p}"] = run(f"reading_{p}", "reading", str(pdf), {"RAG_PARALLEL": p})

    print("\nsetup | IRS r/w/d | median s | OpenStax r/w | median s | negatives declined | median s")
    for name in SETUPS:
        row = [name]
        for s in SETS:
            sm = res[name][s]["summary"]
            row.append(f"{sm['no_answer_in_docs: correctly declined']}/{sm['questions']}" if s == "negative_questions"
                       else f"{sm['answered_correct (keyword in answer)']}/{sm['answered_wrong (keyword missing)']}/"
                            f"{sm['declined'] + sm['clarified']}")
            row.append(str(sm["seconds_median_per_question"]))
        print(" | ".join(row))
    for p in ("1", "auto"):
        st, rd = res[f"study_{p}"], res[f"reading_{p}"]
        ok = sum(1 for q in st["review_questions"] if q.get("verified"))
        print(f"RAG_PARALLEL={p}: study {st['seconds']} s ({ok}/{len(st['review_questions'])} verified), "
              f"reading {pdf.name} {rd['seconds']} s")
    print(f"\nDone in {round((time.time() - t0) / 60)} min. Results in logs/stages_*.json")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1] if len(sys.argv) == 2 else None)
