"""Step 6 test: run the full pipeline on the labelled questions.

Usage (from the project root, with Ollama running and qwen2.5:14b pulled):
    python tests/test_generation.py data           # all questions
    python tests/test_generation.py data 10        # first 10 only (quick check)
    python tests/test_generation.py data 0 tests/heldout_questions.json   # another question file
    add --no-judge to skip the model's second opinion (it adds one short call per answer)

A question with "expected_keyword": null has no answer in the documents. For
those, declining (asking for detail or saying unsure) is the correct result.
"""
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")   # test runs do not fill logs/traces.jsonl

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import meter  # noqa: E402
import scoring  # noqa: E402
from library import ALL, open_library  # noqa: E402
from rag import ask, norm, parse  # noqa: E402
from scoring import norm  # noqa: E402  keyword matching ignores dash, quote and abbreviation-dot styles
from config import ANSWER_MODE, CHAT_MODEL, EMBED_MODEL, TABLES  # noqa: E402

JUDGE_ON = "--no-judge" not in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
data_dir = args[0] if len(args) > 0 else str(ROOT / "data")
limit = int(args[1]) if len(args) > 1 and int(args[1]) > 0 else None
qfile = Path(args[2]) if len(args) > 2 else ROOT / "tests" / "questions.json"


def as_list(x):
    return x if isinstance(x, list) else [x]


questions = json.loads(qfile.read_text())
if limit:
    questions = questions[:limit]
earlier_runs = scoring.times_run(qfile, questions)
if earlier_runs:
    print(f"Note: this question set has been run {earlier_runs} time(s) before. If code was changed after "
          "seeing its results, the score is optimistic." + (" It is used up as an honest test." if earlier_runs >= 3 else ""))

library = open_library(data_dir)   # data/ = one collection; collections/ = several, routed (#6)
routed = len(library.names) > 1
collection_of_file = {c.metadata.get("source_file"): name for name, ix in library.indexes.items() for c in ix.chunks}
route_counts = {"to_expected": 0, "elsewhere": 0, "searched_all": 0}
chunks = library.chunks
shown = {c.metadata["chunk_id"]: norm(c.page_content) for c in chunks}
sources = {c.metadata["chunk_id"]: c.metadata.get("source_file") for c in chunks}

counts = {"answered_correct": 0, "answered_wrong": 0,
          "clarified_context_had_answer": 0, "clarified_context_lacked_answer": 0,
          "declined_context_had_answer": 0, "declined_context_lacked_answer": 0,
          "no_answer_in_docs_declined": 0, "no_answer_in_docs_but_answered": 0}
invalid_citations = 0
rewrites_used = 0
latencies = []
details = []

for q in questions:
    unanswerable = q["expected_keyword"] is None
    kws = [] if unanswerable else [norm(k) for k in as_list(q["expected_keyword"])]
    srcs = as_list(q["expected_source"])

    t = time.perf_counter()
    res = library.answer(q["question"])
    latencies.append(time.perf_counter() - t)
    rewrites_used += res["rewrites"]
    expected_collections = {collection_of_file.get(s) for s in srcs} - {None}
    if routed and expected_collections and not unanswerable:
        key = ("searched_all" if res.get("collection") == ALL
               else "to_expected" if res["collection"] in expected_collections else "elsewhere")
        route_counts[key] += 1

    # Did the context given to the model contain the answer?
    context_has = any(
        sources[cid] in srcs and any(k in shown[cid] for k in kws)
        for cid in res["context_ids"])

    if unanswerable:
        correct = res["status"] != "answered"
        counts["no_answer_in_docs_declined" if correct else "no_answer_in_docs_but_answered"] += 1
    elif res["status"] == "answered":
        ans_norm = norm(res["answer"])
        ruling = scoring.ruling_for(q, res["answer"])  # a human ruling on this exact answer wins
        keyword_hit = any(k in ans_norm for k in kws)
        correct = ruling == "accepted" or (keyword_hit and ruling != "rejected")
        counts["answered_correct" if correct else "answered_wrong"] += 1
        invalid_citations += len(res["cited_invalid"])
    else:
        correct = None
        kind = "clarified" if res["status"] == "clarify" else "declined"  # a question back vs "not found"
        key = f"{kind}_context_had_answer" if context_has else f"{kind}_context_lacked_answer"
        counts[key] += 1

    top = (res.get("evidence") or [{}])[0] if res["status"] == "answered" else {}
    source_ok = (top.get("file") in srcs) if (res["status"] == "answered" and srcs and not unanswerable) else None
    verdict = None
    if JUDGE_ON and res["status"] == "answered" and not unanswerable:
        verdict = scoring.judge(q["question"], res["answer"], ask, parse)
    judge_tokens = meter.snapshot()["by_stage"].get("judge")  # kept apart from the product's own tokens

    details.append({
        "question": q["question"],
        "answerable": not unanswerable,
        "status": res["status"],
        "answer": res.get("answer"),
        "answer_mode": res.get("answer_mode"),
        "write_fallback": res.get("write_fallback"),
        "written": res.get("written"),
        "keyword_in_evidence": (any(k in norm(" ".join(e["quote"] for e in res["evidence"] if e.get("cited")))
                                    for k in kws) if res.get("answer_mode") == "write" and kws else None),
        "clarifying_question": res.get("clarifying_question"),
        "keyword_in_answer": correct,
        "context_had_answer": context_has,
        "rewrites": res["rewrites"],
        "cited_valid": res.get("cited_valid"),
        "cited_invalid": res.get("cited_invalid"),
        "seconds": round(latencies[-1], 1),
        "selfcheck": [a["selfcheck"] for a in res.get("trace") or [] if a.get("selfcheck")],
        "partial": res.get("partial"),
        "expected_keyword": q["expected_keyword"],
        "expected_source": srcs,
        "answer_file": top.get("file"),
        "answer_page": top.get("page"),
        "source_ok": source_ok,
        "judge": verdict,
        "ruling": ruling if (res["status"] == "answered" and not unanswerable) else None,
        "tokens": res["tokens"],
        "judge_tokens": judge_tokens,
        "trace": res["trace"],
        "collection": res.get("collection"),
        "route": res.get("route"),
    })
    details[-1]["outcome"] = scoring.outcome(details[-1])
    details[-1]["review_reason"] = scoring.flag_reason(details[-1])
    print(f"[{len(details):>2}/{len(questions)}] {res['status']:<8} "
          f"keyword={correct} context={context_has}  {q['question'][:60]}", flush=True)

n = len(questions)
n_unanswerable = counts["no_answer_in_docs_declined"] + counts["no_answer_in_docs_but_answered"]
answered = counts["answered_correct"] + counts["answered_wrong"]
summary = {
    "chat_model": CHAT_MODEL,
    "embed_model": EMBED_MODEL,
    "tables": TABLES,
    "question_file": qfile.name,
    "questions": n,
    "answerable_questions": n - n_unanswerable,
    "answered": answered,
    "clarified": counts["clarified_context_had_answer"] + counts["clarified_context_lacked_answer"],
    "declined": counts["declined_context_had_answer"] + counts["declined_context_lacked_answer"],
    "answered_correct (keyword in answer)": counts["answered_correct"],
    "answered_wrong (keyword missing)": counts["answered_wrong"],
    "clarified_although_context_had_answer": counts["clarified_context_had_answer"],
    "clarified_and_context_lacked_answer": counts["clarified_context_lacked_answer"],
    "declined_although_context_had_answer": counts["declined_context_had_answer"],
    "declined_and_context_lacked_answer": counts["declined_context_lacked_answer"],
    "no_answer_in_docs: correctly declined": counts["no_answer_in_docs_declined"],
    "no_answer_in_docs: answered anyway": counts["no_answer_in_docs_but_answered"],
    "accuracy_when_answered": round(counts["answered_correct"] / answered, 3) if answered else None,
    "invalid_citations": invalid_citations,
    "rewrites_used": rewrites_used,
    "answer_mode": ANSWER_MODE,
    "seconds_median_per_question": round(statistics.median(latencies), 1),
    "seconds_p95": round(float(np.percentile(latencies, 95)), 1),
    "seconds_total": round(sum(latencies), 1),
}
if routed:
    summary["collections"] = library.names
    summary["routing (answerable questions)"] = route_counts
# Token meter (chat model only; see src/meter.py for what the numbers mean).
if all(d["tokens"]["reported"] for d in details):
    per_q = [d["tokens"]["total"] for d in details]
    stages: dict = {}
    for d in details:
        for name, st in d["tokens"]["by_stage"].items():
            t = stages.setdefault(name, {"calls": 0, "input": 0, "output": 0})
            for k in t:
                t[k] += st[k]
    summary["tokens_per_question_median"] = int(statistics.median(per_q))
    summary["tokens_per_question_p95"] = int(np.percentile(per_q, 95))
    summary["tokens_input_total"] = sum(d["tokens"]["input"] for d in details)
    summary["tokens_output_total"] = sum(d["tokens"]["output"] for d in details)
    summary["tokens_by_stage"] = stages
else:
    summary["tokens"] = "not reported by the chat client"
if ANSWER_MODE == "write":
    ans = [d for d in details if d["status"] == "answered"]
    summary["written_answers"] = sum(d["answer_mode"] == "write" for d in ans)
    summary["fell_back_to_quote"] = sum(bool(d["write_fallback"]) for d in ans)
    summary["sentences_kept"] = sum(len((d["written"] or {}).get("kept", [])) for d in ans)
    summary["sentences_dropped_unsupported"] = sum(len((d["written"] or {}).get("dropped", [])) for d in ans)
    summary["keyword_missing_from_answer_but_in_cited_evidence"] = sum(
        1 for d in ans if d["answerable"] and d["keyword_in_answer"] is False and d["keyword_in_evidence"])
judged = [d["judge_tokens"] for d in details if d["judge_tokens"]]
if judged:
    summary["judge_tokens_total (not part of the product)"] = sum(j["input"] + j["output"] for j in judged)

# Source check and second opinion.
checked = [d for d in details if d["source_ok"] is not None]
summary["answers_from_expected_file"] = f"{sum(d['source_ok'] for d in checked)} of {len(checked)}"
flagged = [d for d in details if d["review_reason"]]
summary["needs_review"] = len(flagged)
summary["times_this_set_was_run_before"] = earlier_runs
summary["question_path"] = str(qfile.resolve())
print(json.dumps(summary, indent=2))

suffix = (("" if qfile.name == "questions.json" else f"_{qfile.stem}") + ("" if TABLES else "_notables")
          + ("_routed" if routed else "") + ("_quote" if ANSWER_MODE == "quote" else "")
          + ("_selfcheck" if config.SELF_CORRECT and ANSWER_MODE == "write" else ""))
out = ROOT / "tests" / f"generation_{CHAT_MODEL.replace(':', '_')}{suffix}.json"
out.write_text(json.dumps({"summary": summary, "details": details}, indent=2, ensure_ascii=False))
print(f"Details saved to {out}")
scoring.log_run(qfile, questions, counts["answered_correct"], counts["answered_wrong"])
if flagged:
    print(f"\n{len(flagged)} answer(s) need a human look (keyword check and the model disagree):")
    for d in flagged:
        print(f"  - {d['question'][:70]}  [{d['review_reason']}]")
    print(f"Rule on them with:  python3 tests/review.py {out.relative_to(ROOT)}")
