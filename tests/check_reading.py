"""Faster PDF reading (bottleneck work) on the Mac: speed, same table rows, and accuracy with PDFium text.
Not part of the offline suite.

    caffeinate -dims .venv/bin/python tests/check_reading.py

1. Reading speed: every PDF in localtest/blog/both, data/ and collections/ is read three ways, each in
   its own process: pypdf text with every page given to the table reader (as before), pypdf with the
   table prefilter (config.TABLE_PREFILTER), and PDFium text with the prefilter (RAG_PDF_TEXT=pdfium).
   The table rows must be the same in all three.
2. Accuracy with PDFium text: the IRS (20) and OpenStax (25) development questions and the 16 negative
   questions (tests/test_generation.py, no judge), compared with logs/stages_single.json from
   2026-12-09 (same Mac, same models, pypdf text): IRS 17/2/1, OpenStax 15/10, negatives 15/16.
   The test folder is read again with PDFium text first (a new index for that setting).

Writes logs/reading_check.json. About 20-30 minutes.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
OUT = ROOT / "logs" / "reading_check.json"
READS = {"before": {"RAG_PDF_TEXT": "pypdf", "RAG_TABLE_PREFILTER": "0"},
         "prefilter": {"RAG_PDF_TEXT": "pypdf", "RAG_TABLE_PREFILTER": "1"},
         "pdfium": {"RAG_PDF_TEXT": "pdfium", "RAG_TABLE_PREFILTER": "1"}}
SETS = ["irs_dev_questions", "public_dev_questions", "negative_questions"]


def pdfs() -> list[Path]:
    import check_selfcheck
    found = []
    for folder in (check_selfcheck.BOTH, ROOT / "data", ROOT / "collections"):
        if folder.is_dir():
            found += sorted(p for p in folder.rglob("*.pdf") if "removed" not in p.parts)
    seen, out = set(), []
    for p in found:   # the same file copied into several folders is read once
        key = (p.name, p.stat().st_size)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def child_read(label: str) -> None:
    os.environ["RAG_TRACE"] = "0"
    import loader
    out = {}
    for p in pdfs():
        t = time.time()
        docs, ocr = loader._load_pdf(p)
        rows = [line for d in docs for line in d.page_content.splitlines() if " | " in line]
        out[p.name] = {"pages": len(docs), "seconds": round(time.time() - t, 1), "ocr_pages": ocr,
                       "table_rows": len(rows), "rows_hash": hashlib.sha1("\n".join(rows).encode()).hexdigest()[:12]}
        print(f"  [{label}] {p.name}: {out[p.name]['seconds']} s", flush=True)
    (ROOT / "logs" / f"reading_{label}.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    import check_selfcheck
    check_selfcheck.setup(sys.argv[1] if len(sys.argv) > 1 else None)
    OUT.parent.mkdir(exist_ok=True)
    t0 = time.time()
    res = {"time": time.strftime("%Y-%m-%d %H:%M"), "reading": {}}
    for label, env in READS.items():
        print(f"Reading every PDF: {label}...", flush=True)
        subprocess.run([sys.executable, __file__, "--read", label], cwd=ROOT, check=True, env={**os.environ, **env})
        res["reading"][label] = json.loads((ROOT / "logs" / f"reading_{label}.json").read_text())
    names = list(res["reading"]["before"])
    res["rows_identical"] = {n: len({res["reading"][k][n]["rows_hash"] for k in READS}) == 1 for n in names}
    OUT.write_text(json.dumps(res, indent=1))
    os.environ.update({"RAG_PDF_TEXT": "pdfium", "RAG_TABLE_PREFILTER": "1", "RAG_TRACE": "0"})
    res["accuracy_pdfium"] = {}
    for name in SETS:
        print(f"Accuracy with PDFium text: {name}...", flush=True)
        res["accuracy_pdfium"][name] = check_selfcheck.run_set(name)["summary"]
        OUT.write_text(json.dumps(res, indent=1))
    before = ROOT / "logs" / "stages_single.json"
    if before.exists():
        b = json.loads(before.read_text())
        res["accuracy_pypdf_2026_12_09"] = {s: b[s]["summary"] for s in SETS if s in b}
    res["minutes"] = round((time.time() - t0) / 60, 1)
    OUT.write_text(json.dumps(res, indent=1))

    print("\nfile | pages | before s | prefilter s | pdfium s | rows same")
    for n in names:
        r = [res["reading"][k][n] for k in READS]
        print(f"{n} | {r[0]['pages']} | {r[0]['seconds']} | {r[1]['seconds']} | {r[2]['seconds']} | {res['rows_identical'][n]}")
    for s in SETS:
        sm = res["accuracy_pdfium"][s]
        print(s, {k: v for k, v in sm.items() if "correct" in k or "wrong" in k or "declined" in k or "median" in k})
    print(f"\nDone in {res['minutes']} min. Results in logs/reading_check.json")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--read":
        child_read(sys.argv[2])
    else:
        main()
