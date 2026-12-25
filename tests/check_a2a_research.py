"""Research in one process against research delegated to two library agents over A2A (step B),
with the real models. Not part of the offline suite; run once on the Mac.

Start the server first (multi-user mode, A2A on), then run this in a second terminal:

    RAG_A2A=1 RAG_MULTIUSER=1 RAG_ADMINS=admin@localhost scripts/start.sh
    caffeinate -dims .venv/bin/python tests/check_a2a_research.py

Each question of tests/public/a2a_research_questions.json (6, written for this check, run once:
3 on IRS p501 in the common library, 2 on the system design book in localuser's own documents,
1 that no document answers) is researched twice, at standard depth:
  1. in-process: "/research <question>" sent to the server as localuser, who sees the common
     library and their own documents; the server runs the whole research itself.
  2. over A2A: this script is the coordinator (planner, analyst, writer, checker on this Mac's
     model) and sends every part to two agents: the same server acting as admin@localhost (common
     library only) and as localuser@localhost (common plus own documents).
Both see the same documents in total, so a difference comes from the delegation. The two take
turns going first, since the second can be helped by answers the first saved. Web search is off on
both sides: research asked over A2A never adds web pages (agents only read).

Measured per question, written to logs/a2a_research_check.json after every question: seconds,
model calls and tokens (for A2A also the tokens spent in the agents), key-fact coverage of the
report (the share of the question's key facts, each a list of accepted words, found in it), quotes
found, agents that failed, and for the unanswerable question whether it was declined.

What to expect, said before the run: A2A slower (the agents and the coordinator share one model)
with about the same coverage. The point is to see delegation work, not speed.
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
import a2a_remote  # noqa: E402
import research  # noqa: E402

URL = os.environ.get("RAG_A2A_CHECK_URL", f"http://127.0.0.1:{os.environ.get('RAG_PORT', '8000')}")
OUT = ROOT / "logs" / "a2a_research_check.json"
QUESTIONS = ROOT / "tests" / "public" / "a2a_research_questions.json"
RUN_LINE = re.compile(r"(\d+) model calls, (\d+) tokens.*?, ([\d.]+) s\.")


def coverage(text: str, facts: list[list[str]]) -> float | None:
    if not facts:
        return None
    low = text.lower()
    return round(100 * sum(any(w.lower() in low for w in f) for f in facts) / len(facts), 1)


def declined(report: str) -> bool:
    return "Not found: the documents do not answer this" in report or "could not find" in report.lower()


def in_process(q: str) -> dict:
    agent = a2a_remote.Agent(URL, a2a_remote.default_key(), "localuser@localhost")
    t = time.time()
    got = a2a_remote.ask_all([agent], f"/research {q}")[0]
    report = got.get("answer") or ""
    m = RUN_LINE.search(report)
    return {"seconds": round(time.time() - t, 1), "status": got["status"], "error": got.get("error"),
            "calls": int(m.group(1)) if m else None, "tokens": int(m.group(2)) if m else None,
            "report": report}


def over_a2a(q: str) -> dict:
    agents = [a2a_remote.Agent(URL, a2a_remote.default_key(), "admin@localhost"),
              a2a_remote.Agent(URL, a2a_remote.default_key(), "localuser@localhost")]
    t = time.time()
    state = research.run(None, q, depth="standard", agents=agents,
                         progress=lambda s: print("   ", s, flush=True))
    tok = state.get("tokens") or {}
    failed = [a for g in research._all_gathered(state) for a in g.get("agents") or [] if a.get("error")]
    return {"seconds": round(time.time() - t, 1), "status": state["status"], "calls": tok.get("calls"),
            "tokens": tok.get("total"), "agent_tokens": state.get("agent_tokens"), "quotes": len(state["quotes"]),
            "agent_failures": failed, "run": state["run_id"], "report": state["report"]}


def main() -> None:
    qs = json.loads(QUESTIONS.read_text())
    out = {"url": URL, "questions": []}
    OUT.parent.mkdir(exist_ok=True)
    for i, item in enumerate(qs, 1):
        q, facts = item["question"], item.get("key_facts") or []
        print(f"\n[{i}/{len(qs)}] {q}", flush=True)
        row = {"question": q, "answerable": bool(facts)}
        order = (("in_process", in_process), ("a2a", over_a2a))
        for name, fn in (order if i % 2 else order[::-1]):   # take turns going first (saved answers)
            print(f"  {name}...", flush=True)
            r = fn(q)
            r["coverage"] = coverage(r["report"], facts)
            r["declined"] = declined(r["report"])
            print(f"  {name}: {r['seconds']} s, coverage {r['coverage']}, declined {r['declined']}"
                  + (f", error {r['error']}" if r.get("error") else ""), flush=True)
            row[name] = r
        out["questions"].append(row)
        OUT.write_text(json.dumps(out, indent=1))
    summary = {}
    for name in ("in_process", "a2a"):
        rows = [r[name] for r in out["questions"]]
        cov = [r["coverage"] for r in rows if r["coverage"] is not None]
        summary[name] = {"median_seconds": statistics.median(r["seconds"] for r in rows),
                         "mean_coverage": round(statistics.mean(cov), 1) if cov else None,
                         "unanswerable_declined": [r["declined"] for x, r in zip(out["questions"], rows)
                                                   if not x["answerable"]]}
    out["summary"] = summary
    OUT.write_text(json.dumps(out, indent=1))
    print("\n" + json.dumps(summary, indent=1))
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
