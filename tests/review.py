"""Rule on the answers where the keyword check and the model disagree.

Usage (from the project root, after tests/test_generation.py):
    python3 tests/review.py tests/generation_qwen2.5_14b_reviewed_questions.json

For each flagged answer you see the question, the answer, where it came from and why it
was flagged. Press r (the answer is right), w (it is wrong) or s (skip).
Your ruling is saved in the question file next to that question, for that exact answer:
    accepted_answers   counts as right on every later run
    wrong_answers      counts as wrong even if the expected keyword appears
The question file is backed up once as <name>.bak before the first change.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "generation_qwen2.5_14b.json"
data = json.loads(results_path.read_text())
qpath = Path(data["summary"]["question_path"])
questions = json.loads(qpath.read_text())
by_text = {q["question"]: q for q in questions}

todo = [d for d in data["details"] if d.get("review_reason")]
if not todo:
    sys.exit("Nothing to review: the keyword check and the model agree on every answer.")
print(f"{len(todo)} answer(s) to review. Question file: {qpath}\n")

backed_up, changed = False, 0
for i, d in enumerate(todo, 1):
    q = by_text.get(d["question"])
    if q is None:
        print(f"[{i}/{len(todo)}] skipped: the question is no longer in {qpath.name}: {d['question'][:60]}")
        continue
    page = f", page {d['answer_page']}" if d.get("answer_page") else ""
    print(f"[{i}/{len(todo)}] {d['question']}")
    print(f"  Answer: {d['answer']}")
    print(f"  From: {d.get('answer_file')}{page}")
    print(f"  Expected keyword: {d.get('expected_keyword')}")
    print(f"  Why flagged: {d['review_reason']}")
    choice = ""
    while choice not in ("r", "w", "s", "q"):
        choice = input("  Is the answer right? [r]ight / [w]rong / [s]kip / [q]uit: ").strip().lower()[:1]
    if choice == "q":
        break
    if choice == "s":
        print()
        continue
    field = "accepted_answers" if choice == "r" else "wrong_answers"
    if d["answer"] not in q.setdefault(field, []):
        q[field].append(d["answer"])
    if not backed_up:
        shutil.copy(qpath, qpath.with_suffix(qpath.suffix + ".bak"))
        backed_up = True
    qpath.write_text(json.dumps(questions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    changed += 1
    print("  Saved.\n")

print(f"Done. {changed} ruling(s) saved. Run the test again to see the corrected score.")
