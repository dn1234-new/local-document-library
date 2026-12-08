"""Show why questions were not answered, or were answered without the expected keyword.

Usage (from the project root, after tests/test_generation.py):
    python tests/inspect_results.py          # only problem questions
    python tests/inspect_results.py all      # every question
    python tests/inspect_results.py all tests/generation_qwen2.5_14b_heldout_questions.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
show_all = len(sys.argv) > 1 and sys.argv[1] == "all"
path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tests" / "generation_qwen2.5_14b.json"
details = json.loads(path.read_text())["details"]

for x in details:
    if x.get("answerable") is False:
        problem = x["status"] == "answered"
    else:
        problem = x["status"] != "answered" or x["keyword_in_answer"] is False
    if not (show_all or problem):
        continue
    print(f"{x['question']}\n  status: {x['status']}  keyword_in_answer: {x['keyword_in_answer']}")
    if x.get("answer"):
        print(f"  answer: {x['answer'][:200]}")
    if x.get("clarifying_question"):
        print(f"  asked:  {x['clarifying_question']}")
    for step in x["trace"]:
        print(f"  search: {step['query'][:80]}  ({step['units_passed']}/{step['units_scored']} sentences passed the rules)")
        for u in step["top_units"][:5]:
            flag = "PASS" if not u["rejected"] else "REJECT " + "; ".join(u["rejected"])
            neg = " [NOT]" if u["negated"] else ""
            print(f"    {u['score']:.3f}{neg} {flag}\n          {u['text'][:150]}")
    print()
