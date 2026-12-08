"""Compare two test runs question by question.

Usage (from the project root):
    python3 tests/compare_runs.py tests/results_before/generation_X.json tests/generation_X.json

Prints the headline numbers side by side, then every question whose result changed
(right, wrong, declined...) or whose answer text changed. Copy the old result file
before a run you want to compare against; a new run overwrites generation_*.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from scoring import outcome  # noqa: E402

if len(sys.argv) != 3:
    sys.exit(__doc__)
old, new = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])


def table(run: dict) -> dict:
    rows = {}
    for d in run["details"]:
        rows[d["question"]] = d.get("outcome") or outcome(d)
    return rows


def counts(rows: dict) -> dict:
    out: dict = {}
    for v in rows.values():
        out[v] = out.get(v, 0) + 1
    return out


old_rows, new_rows = table(old), table(new)
print(f"{'':28}{'old':>8}{'new':>8}")
oc, nc = counts(old_rows), counts(new_rows)
for k in ("right", "wrong", "declined", "declined_ok", "answered_anyway"):
    if oc.get(k) or nc.get(k):
        print(f"{k:28}{oc.get(k, 0):>8}{nc.get(k, 0):>8}")
for k in ("seconds_median_per_question", "tokens_per_question_median"):
    a, b = old["summary"].get(k), new["summary"].get(k)
    if a is not None or b is not None:
        print(f"{k:28}{str(a):>8}{str(b):>8}")

old_d = {d["question"]: d for d in old["details"]}
changes = 0
for d in new["details"]:
    q = d["question"]
    if q not in old_d:
        continue
    before, after = old_rows[q], new_rows[q]
    ans_before, ans_after = old_d[q].get("answer"), d.get("answer")
    if before != after or (ans_before != ans_after and (ans_before or ans_after)):
        changes += 1
        print(f"\n{q[:100]}\n  {before} -> {after}")
        if ans_before != ans_after:
            print(f"  before: {str(ans_before)[:160]}\n  after:  {str(ans_after)[:160]}")
only_new = [q for q in new_rows if q not in old_rows]
print(f"\n{changes} question(s) changed. {len(only_new)} only in the new run, "
      f"{len([q for q in old_rows if q not in new_rows])} only in the old run.")
