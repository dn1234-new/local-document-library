"""Offline check of the sentence picker's rules. Needs no Ollama.

For every labelled question, it finds the units (sentences) in the expected
source that contain the expected keyword, and checks that the rules in
picker.py do not reject all of them. A question listed under "blocked" would
never be answered correctly, whatever the similarity scores say.

Usage (from the project root):
    python tests/test_picker.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collection import load_collection  # noqa: E402
from picker import candidate_units, check, configure  # noqa: E402

configure(load_collection(str(ROOT / "data")))  # the condition groups of the data/ collection


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def as_list(x):
    return x if isinstance(x, list) else [x]


chunks = json.loads((ROOT / "tests" / "chunks.json").read_text())
questions = json.loads((ROOT / "tests" / "questions.json").read_text())

blocked, not_found, ok = [], [], 0
for q in questions:
    kws = [norm(k) for k in as_list(q["expected_keyword"])]
    srcs = as_list(q["expected_source"])
    units = [u for c in chunks if c["source_file"] in srcs for u in (x["text"] for x in candidate_units(c["text"]))]
    hits = [u for u in units if any(k in norm(u) for k in kws)]
    if not hits:
        not_found.append(q["question"])
        continue
    if all(check(q["question"], u) for u in hits):
        blocked.append((q["question"], hits[0], check(q["question"], hits[0])))
    else:
        ok += 1

print(f"questions: {len(questions)}  passable: {ok}  blocked by rules: {len(blocked)}  "
      f"keyword split across units: {len(not_found)}")
for question, unit, reasons in blocked:
    print(f"\nBLOCKED  {question}\n  unit: {unit[:160]}\n  why:  {reasons}")
for question in not_found:
    print(f"\nKEYWORD NOT IN ANY SINGLE UNIT  {question}")
