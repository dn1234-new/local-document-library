"""Contention check: how much slower do answers get while background work runs? Run on the Mac,
with Ollama running (the normal server may keep running, but should be idle):

    caffeinate -dims .venv/bin/python tests/check_contention.py [path/to/big-book.pdf]

The same QUESTIONS IRS questions (library/common, which must hold the IRS publication) are answered
three times, one at a time, in this process:

  1. idle: nothing else running;
  2. summaries: chapter summaries of the big book are being written in the background
     (into a temporary folder, so they are really written, not read from earlier runs);
  3. indexing: the big book is being read from scratch in the background (a copy in a temporary
     folder: text or OCR, chunks, embeddings; embeddings already computed for the same text are
     reused from the embedding cache, so this phase mostly loads the CPU).

The big book: the path given, else the largest PDF in library/users/*/ (your own uploads).
Results go to logs/contention_check.json: median and slowest seconds per phase, the slowdown
against idle, and whether each answer kept its status. This decides whether separate model
pools (answering vs. background work) are worth designing: a small slowdown means no.
"""
import json
import shutil
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import library  # noqa: E402
import outline  # noqa: E402
import rag  # noqa: E402
import summary  # noqa: E402
import tenancy  # noqa: E402

QUESTIONS = 10
WARMUP = 20   # seconds the background work runs before the first question
OUT = ROOT / "logs" / "contention_check.json"


def big_book() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).expanduser().resolve()
    found = sorted((tenancy.LIBRARY_DIR / "users").glob("*/*.pdf"), key=lambda p: p.stat().st_size, reverse=True)
    if not found:
        sys.exit("No PDF in library/users/*/: give the path of a big book as the argument.")
    return found[0]


def ask_all(lib, questions: list[str], phase: str) -> list[dict]:
    out = []
    for n, q in enumerate(questions, 1):
        t = time.perf_counter()
        r = lib.answer(q)
        secs = round(time.perf_counter() - t, 2)
        out.append({"question": q, "seconds": secs, "status": r["status"]})
        print(f"  [{phase}] {n}/{len(questions)} {secs:6.1f} s  {r['status']:9}  {q[:60]}", flush=True)
    return out


def summaries_forever(book: Path, stop: threading.Event, done: list) -> None:
    index = rag.open_collection(str(book.parent), store_name=library.store_name(book.parent))
    o = outline.outline(index, book.name)
    top = [it for it in o["items"] if it.get("page") and (it.get("level") or 1) == 1]
    if not top:
        print("  (the book has no outline: no summaries to write)", flush=True)
        return
    while not stop.is_set():
        for n, it in enumerate(top):
            if stop.is_set():
                return
            last = next((x["page"] - 1 for x in top[n + 1:] if x["page"] > it["page"]), None)
            t = time.perf_counter()
            summary.write_summary(index, book.name, it, last)
            done.append({"chapter": it["title"], "seconds": round(time.perf_counter() - t, 1)})
        summary.STORE_DIR = Path(tempfile.mkdtemp())   # all done: write them again


def index_copy(book: Path, done: list) -> None:
    tmp = Path(tempfile.mkdtemp()) / "book"
    tmp.mkdir()
    shutil.copy2(book, tmp / book.name)
    saved = rag.STORE
    rag.STORE = "memory"   # no store left behind in index_store/
    t = time.perf_counter()
    try:
        rag.open_collection(str(tmp))
        done.append({"indexed_seconds": round(time.perf_counter() - t, 1)})
    finally:
        rag.STORE = saved
        shutil.rmtree(tmp.parent, ignore_errors=True)


def stats(rows: list[dict]) -> dict:
    s = [r["seconds"] for r in rows]
    return {"median": round(statistics.median(s), 2), "slowest": max(s), "total": round(sum(s), 1)}


def main() -> None:
    common = tenancy.common_dir()
    if not common.is_dir():
        sys.exit(f"No common library at {common}")
    book = big_book()
    questions = [q["question"] for q in json.loads((ROOT / "tests" / "public" / "irs_dev_questions.json").read_text())][:QUESTIONS]
    print(f"Common library: {common}\nBig book: {book.name} ({book.stat().st_size // 2**20} MB)", flush=True)
    lib = library.open_library(str(common))
    lib.answer(questions[0])   # load the models first, so the idle phase is not charged for it
    results = {"book": book.name, "questions": QUESTIONS}

    print("1. idle", flush=True)
    results["idle"] = ask_all(lib, questions, "idle")

    print("2. while chapter summaries are written", flush=True)
    summary.STORE_DIR = Path(tempfile.mkdtemp())
    stop, made = threading.Event(), []
    th = threading.Thread(target=summaries_forever, args=(book, stop, made), daemon=True)
    th.start()
    time.sleep(WARMUP)
    results["summaries"] = ask_all(lib, questions, "summaries")
    stop.set()
    results["summaries_written"] = made
    print("  waiting for the summary in progress to finish ...", flush=True)
    th.join(timeout=900)

    print("3. while the book is indexed", flush=True)
    indexed = []
    th = threading.Thread(target=index_copy, args=(book, indexed), daemon=True)
    th.start()
    time.sleep(WARMUP)
    results["indexing"] = ask_all(lib, questions, "indexing")
    results["indexing_finished_during_phase"] = bool(indexed)

    idle = stats(results["idle"])
    results["summary"] = {"idle": idle}
    for phase in ("summaries", "indexing"):
        st = stats(results[phase])
        st["slowdown_median"] = round(st["median"] / max(idle["median"], 0.01), 2)
        st["status_changed"] = sum(a["status"] != b["status"] for a, b in zip(results["idle"], results[phase]))
        results["summary"][phase] = st
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print("\nphase       median   slowest   slowdown   status changed")
    for phase, st in results["summary"].items():
        print(f"{phase:10} {st['median']:7.1f} s {st['slowest']:7.1f} s   {st.get('slowdown_median', 1.0):5.2f}x   "
              f"{st.get('status_changed', 0)}")
    print(f"\nWritten to {OUT}")


if __name__ == "__main__":
    main()
