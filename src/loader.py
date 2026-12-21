"""Step 1: load documents (PDF, TXT, MD, DOCX, and the types in src/formats.py) with OCR fallback for scanned PDFs."""
import os
import re
import sys
import threading
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

from config import PDF_TEXT, TABLES
import formats
import workers

SUPPORTED = {".pdf", ".txt", ".md", ".docx"} | formats.SUPPORTED   # more types: src/formats.py
MIN_CHARS_PER_PAGE = 50  # pages with less text than this are treated as scanned


def _load_pdf(path: Path) -> tuple[list[Document], int]:
    """Return page documents and the number of pages read by OCR. A page with almost no text is
    treated as scanned and read by OCR when Tesseract and Poppler are installed; otherwise it is
    left empty and one warning says so (the rest of the file is still read)."""
    pages = _pdfium_pages(path) if PDF_TEXT == "pdfium" else PyPDFLoader(str(path)).load()
    ocr_pages, missed, why = 0, 0, ""
    scanned = [d for d in pages if len(d.page_content.strip()) < MIN_CHARS_PER_PAGE]
    if scanned:
        # The first scanned page is read alone: if OCR is not installed, the rest are not tried.
        # The others are independent and run side by side, one per CPU worker (src/workers.py);
        # OCR runs the tesseract program, so threads are enough.
        first = _ocr_page(path, scanned[0])
        rest = []
        if first is None and len(scanned) > 1:
            if workers.cpu_workers() > 1:
                os.environ.setdefault("OMP_THREAD_LIMIT", "1")   # one core per tesseract, not all of them each
            from progress import Progress
            shown = Progress("Reading scanned pages", len(scanned), "pages")
            count, lock = [1], threading.Lock()

            def one(d):
                err = _ocr_page(path, d)
                with lock:
                    count[0] += 1
                    shown.update(count[0])
                return err
            rest = workers.map_threads(one, scanned[1:])
        results = [first] + rest
        for d, err in zip(scanned, results):
            if err is None:
                ocr_pages += 1
            else:
                why, missed = why or err, missed + 1
        if first is not None:
            missed = len(scanned)
    if missed:
        print(f"Warning: {missed} page(s) of {path.name} look scanned (no text) and could not be read by OCR "
              f"({why}). Install Tesseract and Poppler to read them (Mac: brew install tesseract poppler).",
              file=sys.stderr, flush=True)
    if TABLES:
        _add_table_rows(path, pages)
    return pages, ocr_pages


def _pdfium_pages(path: Path) -> list[Document]:
    """Page texts read by PDFium (pypdfium2, installed with pdfplumber): about 10 times faster than
    pypdf on a 939-page book (1.7 s against 17 s), and it keeps words whole that pypdf splits by
    letter spacing ("Y ou"). A word hyphenated at the end of a line comes back joined ("filing";
    PDFium marks the break with U+FFFE). Metadata as PyPDFLoader gives it, so nothing else changes."""
    import pypdfium2
    doc = pypdfium2.PdfDocument(str(path))
    try:
        n = len(doc)
        out = []
        for i in range(n):
            page = doc[i]
            textpage = page.get_textpage()
            text = textpage.get_text_range().replace("\ufffe", "").replace("\r\n", "\n").replace("\r", "\n")
            textpage.close()
            page.close()
            out.append(Document(page_content=text, metadata={"source": str(path), "total_pages": n, "page": i,
                                                             "page_label": str(i + 1)}))
        return out
    finally:
        doc.close()


def _ocr_page(path: Path, d: Document) -> str | None:
    """OCR one scanned page into d (text, then its table rows). None if it worked, else the reason."""
    page_no = int(d.metadata.get("page", 0)) + 1  # pdf2image pages are 1-based
    try:
        import pytesseract
        from pdf2image import convert_from_path
        image = convert_from_path(str(path), dpi=300, first_page=page_no, last_page=page_no)[0]
        d.page_content = pytesseract.image_to_string(image, lang="eng")
        rows = _ocr_table_rows(pytesseract, image)
        if rows:
            d.page_content = d.page_content.rstrip() + "\n\n" + "\n".join(rows)
            d.metadata["table_rows"] = len(rows)
        d.metadata["ocr"] = True
        return None
    except Exception as exc:   # not installed, or the programs it needs are missing
        return f"{type(exc).__name__}: {exc}".splitlines()[0][:160]


_OCR_VALUE = re.compile(r"^[\s$€£(+-]*\d[\d,.\s%$€£)]*$")
_OCR_TITLE = re.compile(r"^\s*table\s+\d+", re.I)


def _ocr_table_rows(pytesseract, image) -> list[str]:
    """Rows of the tables on a scanned page, as "title | label: value" lines (the format of
    src/tables.py). OCR reads a table column by column, so "Head of household" and "23,625" end up
    far apart in its text; here each number is paired with the label on the same line to its left,
    and the nearest "Table N" line above names the table. A failure gives no rows."""
    try:
        from tables import SEP
        d = pytesseract.image_to_data(image, lang="eng", output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    lines: dict = {}
    for i, word in enumerate(d["text"]):
        if not str(word).strip():
            continue
        e = lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]),
                             {"words": [], "top": 10 ** 9, "bottom": 0, "left": 10 ** 9, "right": 0})
        e["words"].append((d["left"][i], str(word)))
        e["top"], e["bottom"] = min(e["top"], d["top"][i]), max(e["bottom"], d["top"][i] + d["height"][i])
        e["left"], e["right"] = min(e["left"], d["left"][i]), max(e["right"], d["left"][i] + d["width"][i])
    found = []
    for (block, _, _), e in lines.items():
        e["block"], e["text"] = block, " ".join(w for _, w in sorted(e["words"]))
        e["y"], e["h"] = (e["top"] + e["bottom"]) / 2, e["bottom"] - e["top"]
        found.append(e)
    rows = []
    for v in found:
        value = v["text"].strip()
        if not _OCR_VALUE.match(value) or not (len(value) >= 3 or any(c in value for c in "$,.%")):
            continue
        labels = [e for e in found if e["block"] != v["block"] and e["right"] < v["left"]
                  and not _OCR_VALUE.match(e["text"]) and abs(e["y"] - v["y"]) < 0.7 * max(v["h"], e["h"])]
        if not labels:
            continue
        label = max(labels, key=lambda e: e["right"])
        titles = [e for e in found if _OCR_TITLE.match(e["text"]) and e["bottom"] <= label["top"]]
        title = max(titles, key=lambda e: e["bottom"])["text"] if titles else "Table"
        rows.append(f"{title}{SEP}{label['text'].strip()}: {value}")
    return rows


def _add_table_rows(path: Path, pages: list[Document]) -> None:
    """Append each table's rows (src/tables.py) after pypdf's text for that page.
    pypdf's text stays as it is; a failure leaves the pages unchanged."""
    try:
        from tables import read_tables
        rows = read_tables(path, {int(d.metadata.get("page", i)): d.page_content
                                  for i, d in enumerate(pages)})
    except Exception as exc:   # pdfplumber missing, or it cannot read this file
        print(f"Warning: tables not read for {path.name} ({type(exc).__name__}: {exc})", file=sys.stderr)
        return
    for i, d in enumerate(pages):
        lines = rows.get(int(d.metadata.get("page", i)))
        if lines:
            d.page_content = d.page_content.rstrip() + "\n\n" + "\n".join(lines)
            d.metadata["table_rows"] = len(lines)


def _load_other(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return TextLoader(str(path), encoding="utf-8").load()
    if suffix == ".docx":
        return Docx2txtLoader(str(path)).load()
    if suffix in formats.SUPPORTED:
        return formats.load(path)
    raise ValueError(f"Unsupported file type: {path}")


_WEB_HEADER = re.compile(r"^---\nsource_url: (.+)\ntitle: (.*)\nfetched: (.+)\n---\n+")


def _web_header(doc: Document) -> None:
    """A web page saved by src/webimport.py starts with a header (address, title, date fetched).
    Move it into the metadata, so answers cite the address and the header is not searched."""
    m = _WEB_HEADER.match(doc.page_content)
    if m:
        doc.metadata.update(url=m.group(1).strip(), title=m.group(2).strip(), fetched=m.group(3).strip())
        doc.page_content = doc.page_content[m.end():]


def supported_files(data_dir: str) -> list[Path]:
    """Every readable file under data_dir, in a fixed order (the order of the chunks)."""
    return [p for p in sorted(Path(data_dir).rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED]


def load_file(path: Path) -> tuple[list[Document], dict]:
    """One file: its pieces and a report entry (pieces, characters, OCR pages, error).
    A failing file gives no pieces and the error in the entry; it never raises."""
    entry = {"file": path.name, "pieces": 0, "chars": 0, "ocr_pages": 0, "error": None}
    pieces: list[Document] = []
    try:
        if path.suffix.lower() == ".pdf":
            pieces, entry["ocr_pages"] = _load_pdf(path)
        else:
            pieces = _load_other(path)
        for d in pieces:
            d.metadata["source_file"] = path.name
            if path.suffix.lower() == ".md":
                _web_header(d)
        entry["pieces"] = len(pieces)
        entry["chars"] = sum(len(d.page_content) for d in pieces)
    except Exception as exc:
        pieces = []
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return pieces, entry


def load_documents(data_dir: str) -> tuple[list[Document], list[dict]]:
    """Load every supported file under data_dir.

    Returns the documents and a per-file report with pieces, characters,
    OCR page count and any error. A failing file never stops the run.
    """
    docs: list[Document] = []
    report: list[dict] = []
    for path in supported_files(data_dir):
        pieces, entry = load_file(path)
        docs.extend(pieces)
        report.append(entry)
    return docs, report
