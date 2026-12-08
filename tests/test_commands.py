"""Offline checks: plain-language library requests in the chat server ("list documents",
"reindex"), the "Searching for:" line, notes about skipped files, and that a PDF with scanned
pages is still read when OCR is not available.   python tests/test_commands.py
"""
import io
import os
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import server  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def kind(text):
    p = server._plain(text)
    if len(p.split()) > 10:
        return None
    return "list" if server.LIST_DOCS.match(p) else "reindex" if server.REINDEX.match(p) else None


for t in ["what are the files in system?", "list documents", "Show me all the files", "which documents do you have?",
          "What documents are indexed?", "what files are in the data folder", "what can you search"]:
    check(f"list request: {t!r}", kind(t) == "list", kind(t))
for t in ["reindex the files in data", "Reindex", "re-index the library now", "rescan documents", "refresh the index"]:
    check(f"reindex request: {t!r}", kind(t) == "reindex", kind(t))
for t in ["What documents do I need to file a return?", "which files must a taxpayer keep?",
          "what are the documents required for a dependent", "how do I refresh my memory of the rules?",
          "What is the standard deduction?", "list the filing statuses"]:
    check(f"a real question is not a command: {t!r}", kind(t) is None, kind(t))

check("markdown and case do not count as a rewrite",
      server._plain("what is **EVOLUTIONARY THEORY**") == server._plain("What is evolutionary theory?"))
check("a real rewrite still differs", server._plain("deduction for filing jointly") != server._plain("what is it?"))

d = Path(tempfile.mkdtemp())
(d / "a.pdf").write_bytes(b"%PDF-1.4")
(d / "slides.pptx").write_bytes(b"x")
(d / ".hidden.xlsx").write_bytes(b"x")
(d / "collection.json").write_text("{}")
server.DATA_DIR = d
check("unsupported files are listed, hidden and settings files are not", server.unsupported_files() == ["slides.pptx"],
      server.unsupported_files())
server._status.update(skipped=["slides.pptx"], indexing=None, announce=None)
note = server.status_note()
check("the next answer says a file was not indexed", "Not indexed: slides.pptx" in note, note)
check("only once", server.status_note() == "")

# A PDF with a page that has no text (looks scanned) is still read when OCR fails.
try:
    from pypdf import PdfWriter
    import loader
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    pdf = d / "scan.pdf"
    with pdf.open("wb") as f:
        w.write(f)
    loader.TABLES = False
    import pytesseract  # noqa: F401
    real = pytesseract.image_to_string
    pytesseract.image_to_string = lambda *a, **k: (_ for _ in ()).throw(OSError("tesseract is not installed"))
    import pdf2image
    real_conv = pdf2image.convert_from_path
    pdf2image.convert_from_path = lambda *a, **k: [None]
    err = io.StringIO()
    with redirect_stderr(err):
        pieces, entry = loader.load_file(pdf)
    pytesseract.image_to_string, pdf2image.convert_from_path = real, real_conv
    check("a scanned page without OCR does not fail the whole file", entry["error"] is None and len(pieces) == 1, entry)
    check("one warning says how to install OCR", "brew install tesseract poppler" in err.getvalue(), err.getvalue())
except ImportError as e:
    print(f"SKIP  scanned-page check ({e})")

from headers import trim_headers  # noqa: E402
check("a capitals page header glued to a sentence is left out of the quote",
      trim_headers("A. FOG: AN EVOLUTIONARY THEORY OF CULTURAL DIFFERENTIATION 33 The cultural r/k selection is one.", set())
      == "The cultural r/k selection is one.")
check("a short capitals start is kept", trim_headers("USA AND UK 1945 Peace was signed.", set()) == "USA AND UK 1945 Peace was signed.")
check("a sentence with no header is unchanged", trim_headers("NOTE: The deduction is $15,750.", set()) == "NOTE: The deduction is $15,750.")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
