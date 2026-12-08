"""How well questions are routed to the right collection (#6). Needs Ollama (embeddings only,
no chat model, no tokens).

    python tests/test_routing.py collections

For every question with an expected file, the expected collection is the one holding that
file. The router's choice is checked for several margins (config.ROUTE_MARGIN is the one in
use): "right" = the expected collection, "all" = no collection led by the margin, so every
collection is searched together (the expected file is still searched), "wrong" = another
collection only (the expected file is not searched). Questions with no answer in the documents are listed apart:
for them any collection is fine, as long as the answer step then declines.

questions.json was tuned on in earlier steps. The margin 0.06 was picked after seeing the other
sets' numbers, so heldout_routing_questions.json (written before the fallback) is the honest check.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import ROUTE_MARGIN  # noqa: E402
from library import open_library  # noqa: E402

SETS = ["questions.json", "reviewed_questions.json", "heldout3_questions.json", "heldout_tables_questions.json",
        "heldout_routing_questions.json"]
MARGINS = sorted({0.0, 0.01, 0.02, 0.03, 0.05, ROUTE_MARGIN})


def as_list(x):
    return x if isinstance(x, list) else [x]


def main(root: str) -> None:
    lib = open_library(root)
    if len(lib.names) < 2:
        sys.exit(f"{root} holds one collection; routing needs two or more.")
    where = {c.metadata.get("source_file"): n for n, ix in lib.indexes.items() for c in ix.chunks}
    print("Collections: " + ", ".join(f"{n} ({len(ix.chunks)} chunks)" for n, ix in lib.indexes.items()))
    totals = {m: {"right": 0, "all": 0, "wrong": 0} for m in MARGINS}
    misses = []
    for s in SETS:
        path = ROOT / "tests" / s
        if not path.exists():
            continue
        qs = json.loads(path.read_text(encoding="utf-8"))
        per = {m: {"right": 0, "all": 0, "wrong": 0} for m in MARGINS}
        unanswerable = []
        for q in qs:
            scores = lib.scores(q["question"])
            (first, s1), (second, s2) = list(scores.items())[:2]
            expected = {where.get(f) for f in as_list(q.get("expected_source") or [])} - {None}
            if q.get("expected_keyword") is None or not expected:
                unanswerable.append((q["question"], first, round(s1 - s2, 3)))
                continue
            for m in MARGINS:
                k = "all" if s1 - s2 < m else ("right" if first in expected else "wrong")
                per[m][k] += 1
                totals[m][k] += 1
            if s1 - s2 < ROUTE_MARGIN or first not in expected:
                misses.append((s, q["question"], sorted(expected), first, second, round(s1 - s2, 3)))
        n = sum(per[MARGINS[0]].values())
        print(f"\n{s}: {n} questions with an expected file")
        for m in MARGINS:
            r = per[m]
            mark = "  <- in use" if m == ROUTE_MARGIN else ""
            print(f"  margin {m:.2f}: right {r['right']:>3}  all {r['all']:>3}  wrong {r['wrong']:>3}{mark}")
        for qtext, first, gap in unanswerable:
            print(f"  not in the documents: -> {first} (lead {gap})  {qtext[:70]}")
    n = sum(totals[MARGINS[0]].values())
    print(f"\nALL SETS: {n} questions")
    for m in MARGINS:
        r = totals[m]
        mark = "  <- in use" if m == ROUTE_MARGIN else ""
        print(f"  margin {m:.2f}: right {r['right']:>3} ({100 * r['right'] / n:.1f}%)  all {r['all']:>3}  "
              f"wrong {r['wrong']:>3}{mark}")
    if misses:
        print(f"\nNot routed straight to the expected collection at margin {ROUTE_MARGIN} (all = searched everything):")
        for s, qtext, exp, first, second, gap in misses:
            how = "all" if gap < ROUTE_MARGIN else "WRONG"
            print(f"  [{s}] {how}: expected {exp}, best {first}, next {second}, lead {gap}: {qtext[:70]}")
    r = totals[ROUTE_MARGIN]
    ok = r["wrong"] <= 0.05 * n
    print(f"\n{'PASS' if ok else 'FAIL'}: {r['wrong']} of {n} sent only to a wrong collection "
          f"(pass needs 5% or fewer); {r['right']} straight to the right one, {r['all']} searched all")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "collections"))
