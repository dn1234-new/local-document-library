"""Follow-up question test (roadmap item 3).

Each conversation in tests/followup_conversations.json has earlier turns (hand-written) and one
final message. The final message is answered three ways:
  none    the message as typed (what the chat server did before follow-ups)
  gate    rewritten from the chat only when it looks like a follow-up (the default)
  always  rewritten whenever there is earlier chat
A result is right when the answer holds an expected keyword (or, for questions with no answer in
the documents, when the system declines). The rewritten questions are printed so you can read them.

Usage (from the project root, Ollama running):
    python tests/test_followups.py data
    python tests/test_followups.py data tests/followup_conversations.json
Honest-test rule: the conversations were written once; do not tune condense.py to them afterwards.
Add new conversations of your own for any change.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import condense  # noqa: E402
import meter  # noqa: E402
from rag import answer_question, ask, norm, open_collection, parse  # noqa: E402

MODES = ["none", "gate", "always"]


def as_list(x):
    return x if isinstance(x, list) else [x]


def judge(conv: dict, res: dict) -> str:
    """right | wrong | declined (a decline is right for questions with no answer)."""
    if res["status"] != "answered":
        return "right" if conv["expected_keyword"] is None else "declined"
    if conv["expected_keyword"] is None:
        return "wrong"
    hit = any(norm(k) in norm(res["answer"]) for k in as_list(conv["expected_keyword"]))
    return "right" if hit else "wrong"


def run(data_dir: str, qfile: Path) -> dict:
    convs = json.loads(qfile.read_text())
    index = open_collection(data_dir)
    rows, totals = [], {m: {"right": 0, "wrong": 0, "declined": 0, "tokens": 0, "condense_calls": 0} for m in MODES}
    for c in convs:
        prior = [h["user"] for h in c["history"]]
        last_answer = c["history"][-1]["assistant"] if c["history"] else ""
        row = {"id": c["id"], "kind": c["kind"], "message": c["message"]}
        for mode in MODES:
            meter.reset()
            q = c["message"] if mode == "none" else condense.condense(prior, last_answer, c["message"], ask, parse, mode)
            cond = meter.snapshot()
            res = answer_question(index, q)
            outcome = judge(c, res)
            t = totals[mode]
            t[outcome] += 1
            t["tokens"] += (res["tokens"]["total"] or 0) + (cond["total"] or 0)
            t["condense_calls"] += cond["calls"]
            row[mode] = {"question_searched": q, "outcome": outcome, "status": res["status"],
                         "answer": res.get("answer"), "condense_calls": cond["calls"]}
        print(f"{c['id']:<26} {c['kind']:<24} none={row['none']['outcome']:<8} gate={row['gate']['outcome']:<8} "
              f"always={row['always']['outcome']:<8}", flush=True)
        for mode in ("gate", "always"):
            if row[mode]["question_searched"] != c["message"]:
                print(f"    {mode:<6} rewrote to: {row[mode]['question_searched']}")
        rows.append(row)
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "file": qfile.name, "conversations": len(convs),
            "totals": totals, "rows": rows}


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = args[0] if args else str(ROOT / "data")
    qfile = Path(args[1]) if len(args) > 1 else ROOT / "tests" / "followup_conversations.json"
    out = run(data_dir, qfile)
    print(f"\n{out['conversations']} conversations")
    print(f"{'mode':<8} {'right':>5} {'wrong':>5} {'declined':>8} {'tokens':>7} {'rewrite calls':>14}")
    for m in MODES:
        t = out["totals"][m]
        print(f"{m:<8} {t['right']:>5} {t['wrong']:>5} {t['declined']:>8} {t['tokens']:>7} {t['condense_calls']:>14}")
    print("\n'declined' on a question that has an answer is a miss, not a wrong answer. Read the rewrites above:")
    print("a rewrite that changes what the question asks is the main risk of this feature.")
    results = ROOT / "tests" / "results"
    results.mkdir(exist_ok=True)
    path = results / f"followups_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nFull results: {path}")


if __name__ == "__main__":
    main()
