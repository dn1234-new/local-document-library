"""Document watcher: tells you which answers changed when a document changes.

Usage (from the project root, Ollama running):
    python src/watcher.py data                 # keep watching; check every 10 seconds
    python src/watcher.py data --once          # one check, then exit
    python src/watcher.py data --full          # on a change, re-ask every watched question
    python src/watcher.py data --interval 30   # seconds between checks

First run: there is no list of watched questions yet, so it drafts one into
watch/questions.json and stops. Review it (delete bad questions, add your own,
optionally add "detail": "Premium" to answer a clarifying question), then run again.
That run saves the current answers as the baseline. After that, every change to
a file in data/ is re-indexed (only changed text is embedded again, thanks to the
vector caches) and the answers that changed are shown with old and new quote.

To save tokens, only the questions that could be affected are re-asked:
  - the earlier answer or its close passages came from a changed or removed file, or
  - the earlier result was "not found" or "clarify" and a file was added or changed, or
  - the search for the question now reaches into an added or changed file (checked with
    embeddings only, so it costs no model tokens). This catches a new file that competes
    with an answer from an unchanged file.
Use --full to re-ask everything anyway.

Read-only: it never edits your documents and never searches the web.
Files in data/ are identified by file name.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import rag  # noqa: E402
from collection import load_collection  # noqa: E402
from loader import SUPPORTED  # noqa: E402

WATCH_DIR = ROOT / "watch"
SETTINGS_FILE = "collection.json"


def scan(data_dir: Path) -> dict[str, str]:
    """{relative path: content hash} for every supported file, plus collection.json."""
    out = {}
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and (p.suffix.lower() in SUPPORTED or p.name == SETTINGS_FILE):
            out[str(p.relative_to(data_dir))] = hashlib.sha1(p.read_bytes()).hexdigest()
    return out


def stable_scan(data_dir: Path, wait: float = 2.0) -> dict[str, str]:
    """Scan until two scans in a row agree, so a file still being copied is not read half-written."""
    snap = scan(data_dir)
    for _ in range(30):
        time.sleep(wait)
        again = scan(data_dir)
        if again == snap:
            return snap
        snap = again
    return snap


def diff(old: dict, new: dict) -> dict:
    return {"added": sorted(set(new) - set(old)),
            "removed": sorted(set(old) - set(new)),
            "changed": sorted(k for k in new if k in old and new[k] != old[k])}


def record(result: dict) -> dict:
    """What we remember about one answer."""
    ev = result.get("evidence") or []
    status = "not_found" if result["status"] == "unsure" else result["status"]
    best = ev[0] if ev else {}
    return {"status": status,
            "answer": result.get("answer") if status == "answered" else None,
            "clarifying_question": result.get("clarifying_question"),
            "file": best.get("file") if status == "answered" else None,
            "page": best.get("page") if status == "answered" else None,
            "sources": sorted({e["file"] for e in ev if e.get("file")}),
            "tokens": (result.get("tokens") or {}).get("total") or 0}


def same(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ("status", "answer", "clarifying_question", "file", "page"))


def new_text_is_retrieved(index, question: str, changes: dict) -> bool:
    """Would the search for this question now look inside an added or changed file?
    Uses embeddings only (no chat model), so it costs no model tokens."""
    fresh = {Path(p).name for p in changes["added"] + changes["changed"]}
    if not fresh:
        return False
    ids = rag.context_chunks(index, index.retrieve(question))
    return any(index.chunks[i].metadata.get("source_file") in fresh for i in ids)


def should_reask(prior: dict | None, changes: dict, full: bool, retrieved_new: bool = False) -> bool:
    if full or prior is None or retrieved_new:
        return True
    touched = {Path(p).name for p in changes["added"] + changes["removed"] + changes["changed"]}
    if touched & set(prior.get("sources", [])):
        return True
    if prior["status"] != "answered" and (changes["added"] or changes["changed"]):
        return True
    return False


def files_without_section(data_dir: Path, now: dict) -> list[str]:
    """Documents with no "about" line, but only when collection.json uses per-file sections."""
    sections = load_collection(str(data_dir)).get("files", {})
    if not sections:
        return []
    return [f for f in now if f != SETTINGS_FILE and not sections.get(Path(f).name, {}).get("about")]


def describe(r: dict | None) -> str:
    if r is None:
        return "(no earlier answer)"
    if r["status"] == "answered":
        page = f", page {r['page']}" if r.get("page") else ""
        return f'"{r["answer"]}" ({r["file"]}{page})'
    if r["status"] == "clarify":
        return f"needs a detail: {r['clarifying_question']}"
    return "not found in the documents"


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def draft_questions(data_dir: Path, out: Path) -> None:
    sys.path.insert(0, str(ROOT / "tests"))
    import draft_questions as dq
    tmp = out.with_suffix(".drafted.json")
    dq.main(str(data_dir), 5, tmp)
    drafted = json.loads(tmp.read_text(encoding="utf-8"))
    tmp.unlink()
    out.write_text(json.dumps([{"question": d["question"]} for d in drafted], indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")


def check(data_dir: Path, watch_dir: Path = WATCH_DIR, full: bool = False, settle: float = 2.0) -> dict | None:
    """One check. Returns the report dict, or None when there is nothing to do."""
    watch_dir.mkdir(exist_ok=True)
    qfile, sfile = watch_dir / "questions.json", watch_dir / "state.json"
    if not qfile.exists():
        print("No watched questions yet. Drafting some from your documents...", flush=True)
        draft_questions(data_dir, qfile)
        print(f"\nReview {qfile}: delete weak questions and add your own. Then run again to save the baseline.")
        return None
    questions = load_json(qfile, [])
    if not questions:
        print(f"{qfile} has no questions. Add some, or delete the file to draft new ones.")
        return None
    state = load_json(sfile, {"files": {}, "answers": {}})
    now = stable_scan(data_dir, settle) if state["answers"] else scan(data_dir)
    changes = diff(state["files"], now)
    if state["answers"] and not any(changes.values()):
        return None

    baseline = not state["answers"]
    full = full or baseline or SETTINGS_FILE in changes["added"] + changes["changed"] + changes["removed"]
    try:
        index = rag.open_collection(str(data_dir))
    except ValueError as err:
        report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "changes": changes, "error": str(err),
                  "changed_answers": [], "asked": 0, "total": len(questions), "tokens": 0}
        state["files"] = now
        sfile.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
        return report

    answers, rows, asked, tokens = dict(state["answers"]), [], 0, 0
    for q in questions:
        key = q["question"]
        prior = state["answers"].get(key)
        if not should_reask(prior, changes, full, new_text_is_retrieved(index, key, changes) if prior and not full else False):
            continue
        result = rag.answer_question(index, key, extra_context=(q.get("detail") or None))
        new = record(result)
        asked += 1
        tokens += new["tokens"]
        answers[key] = new
        if not baseline and (prior is None or not same(prior, new)):
            rows.append({"question": key, "was": describe(prior), "now": describe(new),
                         "important": prior is None or prior["status"] != new["status"]})
    # Drop answers for questions that were removed from the list.
    answers = {k: v for k, v in answers.items() if k in {q["question"] for q in questions}}
    state = {"files": now, "answers": answers}
    sfile.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "baseline": baseline, "changes": changes, "full": full,
            "changed_answers": rows, "asked": asked, "total": len(questions), "tokens": tokens,
            "no_section": files_without_section(data_dir, now)}


def render(report: dict) -> str:
    lines = [f"# Watcher report {report['time']}", ""]
    ch = report["changes"]
    if report.get("baseline"):
        lines.append(f"Baseline saved: {report['asked']} answers recorded from {len(ch['added'])} file(s).")
    else:
        for label in ("added", "changed", "removed"):
            if ch[label]:
                lines.append(f"- {label.capitalize()}: {', '.join(ch[label])}")
    if report.get("error"):
        lines += ["", f"Could not re-index: {report['error']}"]
        return "\n".join(lines)
    if not report.get("baseline"):
        lines += ["", f"Re-asked {report['asked']} of {report['total']} watched questions"
                      f"{' (full check)' if report.get('full') else ''}, {report['tokens']} model tokens.", ""]
        if not report["changed_answers"]:
            lines.append("No answers changed.")
        for r in report["changed_answers"]:
            lines += [f"{'IMPORTANT ' if r['important'] else ''}Q: {r['question']}",
                      f"  was: {r['was']}", f"  now: {r['now']}", ""]
    if report.get("no_section"):
        lines += ["", f"No \"about\" line in collection.json for: {', '.join(report['no_section'])}.",
                  "Run python src/describe_files.py data to draft them."]
    return "\n".join(lines)


def report_and_save(report: dict, watch_dir: Path = WATCH_DIR) -> None:
    text = render(report)
    print("\n" + text, flush=True)
    (watch_dir / "report.md").write_text(text + "\n", encoding="utf-8")
    with (watch_dir / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False) + "\n")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = Path(args[0] if args else ROOT / "data").resolve()
    full, once = "--full" in sys.argv, "--once" in sys.argv
    interval = 10.0
    if "--interval" in sys.argv:
        interval = float(sys.argv[sys.argv.index("--interval") + 1])
    print(f"Watching {data_dir}" + ("" if once else f" every {interval:g}s. Ctrl+C to stop."), flush=True)
    while True:
        had_questions = (WATCH_DIR / "questions.json").exists()
        report = check(data_dir, full=full)
        if report:
            report_and_save(report)
        if once or not had_questions:
            return
        full = False  # --full applies to the first check only
        try:
            time.sleep(interval)
        except KeyboardInterrupt:
            print("\nStopped.")
            return


if __name__ == "__main__":
    main()
