"""Multi-agent research (src/research.py) against the single answer, with the real models. Not part of
the offline suite.

    caffeinate -dims .venv/bin/python tests/check_research.py

Asks each question of tests/public/research_questions.json (10 broad questions on IRS p501 and the
OpenStax chapter, written for this check and run once, plus 2 the documents do not answer) twice:
the normal single answer (library.answer) and /research at standard depth. Uses the test folder
localtest/blog/both (made as in tests/check_selfcheck.py if missing). Web search is off.

Measured per question, written to logs/research_check.json after every question:
  - coverage: the share of the question's key facts (each a list of accepted words) found in the
    answer text; for research, in the checked report sentences. Also the coverage of everything
    shown (answer plus quotes), and of all quotes the gatherers found (what the writer could use).
  - for research: sentences kept and left out by the checker, parts, gap searches
  - seconds, model calls and tokens
  - the 2 unanswerable questions: right when no answer / no checked report sentence is given

Decision rule, set before the run: research is kept if its mean answer coverage beats the single
answer by at least 15 points and it declines both unanswerable questions; the time and token cost
are reported for you to weigh. Keyword coverage favors longer answers, so read a few reports too
(logs/research_runs/<run>/report.md).
"""
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["RAG_TRACE"] = "0"
os.environ["RAG_RESEARCH_WEB"] = "0"
os.environ["RAG_AUTO_WEB"] = "0"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
OUT = ROOT / "logs" / "research_check.json"


def norm(text: str) -> str:
    text = str(text or "").lower().replace("’", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"(?<=\d),(?=\d{3})", "", re.sub(r"\s+", " ", text))


def coverage(text: str, facts: list[list[str]]) -> float | None:
    if not facts:
        return None
    t = norm(text)
    return round(sum(1 for g in facts if any(norm(a) in t for a in g)) / len(facts), 3)


def main() -> None:
    import faulthandler
    OUT.parent.mkdir(exist_ok=True)
    # Every 5 minutes, where each thread is (a stuck run can then be diagnosed from this file).
    stacks = (ROOT / "logs" / "research_stacks.txt").open("w")
    faulthandler.dump_traceback_later(300, repeat=True, file=stacks)
    import check_selfcheck
    check_selfcheck.setup(sys.argv[1] if len(sys.argv) > 1 else None)
    import research
    from library import open_library
    research.RUN_DIR = ROOT / "logs" / "research_runs"
    questions = json.loads((ROOT / "tests" / "public" / "research_questions.json").read_text())
    lib = open_library(str(check_selfcheck.BOTH))
    out = {"time": time.strftime("%Y-%m-%d %H:%M"), "questions": []}
    OUT.parent.mkdir(exist_ok=True)
    t0 = time.time()
    for n, q in enumerate(questions, 1):
        facts = q["facts"]
        print(f"[{n}/{len(questions)}] single answer: {q['question'][:70]}", flush=True)
        t = time.time()
        b = lib.answer(q["question"])
        b_secs = round(time.time() - t, 1)
        b_answer = (b.get("answer") or "") if b.get("status") == "answered" else ""
        b_shown = b_answer + " " + " ".join(e.get("quote", "") for e in b.get("evidence") or [])
        print(f"[{n}/{len(questions)}] research...", flush=True)
        t = time.time()
        st = research.run(lib, q["question"], depth="standard", progress=lambda m: print("    " + m, flush=True))
        r_secs = round(time.time() - t, 1)
        sents = [s["text"] for sec in (st["steps"].get("check") or {}).get("sections", []) for s in sec["sentences"]]
        if st.get("mode") == "single":
            g = st["steps"]["gather"][0]
            sents = [g.get("answer") or ""] if g.get("status") == "answered" else []
        quotes = " ".join(x["quote"] for x in st["quotes"])
        rec = {"question": q["question"], "answerable": bool(facts),
               "single": {"status": b.get("status"), "answer": b_answer, "coverage": coverage(b_answer, facts),
                          "coverage_shown": coverage(b_shown, facts), "seconds": b_secs,
                          "calls": (b.get("tokens") or {}).get("calls"), "tokens": (b.get("tokens") or {}).get("total"),
                          "declined": b.get("status") != "answered"},
               "research": {"run_id": st["run_id"], "status": st["status"], "mode": st.get("mode"),
                            "parts": st.get("parts"), "sentences": sents,
                            "dropped": len((st["steps"].get("check") or {}).get("dropped", [])),
                            "gaps_searched": [g["question"] for g in st["steps"].get("gather_gaps") or []],
                            "quotes": len(st["quotes"]),
                            "coverage": coverage(" ".join(sents), facts),
                            "coverage_shown": coverage(st["report"], facts),
                            "coverage_quotes": coverage(quotes, facts),
                            "seconds": r_secs, "calls": st["tokens"]["calls"], "tokens": st["tokens"]["total"],
                            "declined": not sents, "skipped": st.get("skipped")}}
        out["questions"].append(rec)
        OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
        print(f"    coverage single {rec['single']['coverage']} vs research {rec['research']['coverage']}; "
              f"{b_secs} s vs {r_secs} s", flush=True)

    ans = [r for r in out["questions"] if r["answerable"]]
    neg = [r for r in out["questions"] if not r["answerable"]]

    def mean(key, mode):
        return round(100 * statistics.mean(r[mode][key] for r in ans), 1)

    def med(key, mode):
        return statistics.median(r[mode][key] or 0 for r in out["questions"])
    summary = {}
    for mode in ("single", "research"):
        summary[mode] = {"coverage_%": mean("coverage", mode), "coverage_shown_%": mean("coverage_shown", mode),
                         "unanswerable_declined": f"{sum(r[mode]['declined'] for r in neg)}/{len(neg)}",
                         "median_seconds": med("seconds", mode), "median_calls": med("calls", mode),
                         "median_tokens": med("tokens", mode)}
    summary["research"]["coverage_quotes_%"] = mean("coverage_quotes", "research")
    summary["research"]["sentences_kept"] = sum(len(r["research"]["sentences"]) for r in ans)
    summary["research"]["sentences_dropped"] = sum(r["research"]["dropped"] for r in ans)
    gain = summary["research"]["coverage_%"] - summary["single"]["coverage_%"]
    summary["keep_by_rule"] = gain >= 15 and all(r["research"]["declined"] for r in neg)
    out["summary"] = summary
    out["minutes"] = round((time.time() - t0) / 60, 1)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print("\n" + json.dumps(summary, indent=1))
    print(f"\nDone in {out['minutes']} min. Results in {OUT}, reports in logs/research_runs/.")


if __name__ == "__main__":
    main()
