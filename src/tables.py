"""Read the tables on a PDF page as one line per row, with the column headers on every row.

Why: pypdf reads text in drawing order. A table such as a schedule of dates comes
out one column at a time (all headers, then all dates), so no single sentence says
"Renewal Date: Mar. 1 2027", and the sentence picker cannot quote it.

pdfplumber (MIT licence) finds the table cells. Each data row becomes one line that
carries a label (the short line just above the table, e.g. "ANNUAL") and the headers:

    ANNUAL | Renewal Date: Mar. 1 2027 (5:00 PM, UTC); Price Change: Apr. 1 2027

These lines are ADDED after pypdf's page text (loader.py); pypdf's text is not changed,
so nothing that was found before can be lost. config.TABLES switches this off.

Rules (all generic, none for a particular file):
  - a table needs at least 2 rows and 2 columns that hold text;
  - a first row with one filled cell is a title: it becomes the label;
  - the first row is the header unless one of its cells is long (> HEADER_MAX_CHARS),
    which means the table has no header (a list of notes laid out as a table);
  - a row whose first cell is empty and that fills more than half the columns (in a table
    with a header) shares the first cell of the row above: a merged cell, such as one
    filing status over two age rows;
  - a row whose first cell is empty and that fills at most half the columns continues
    the row above (a wrapped cell, e.g. "Term 2" under "Term 1");
  - in a table of 3+ columns, a row with only its first cell filled ("Others") names
    the rows below it, and they start with it;
  - two-column tables have no header: each row is "name: value";
  - the label is "Table" when the line above ends a sentence;
  - a first column of rising numbers (1, 2, 3) becomes a "(1)" prefix, and the header
    cells move over it when the header has exactly one cell fewer;
  - a row of a table with no header and no title is skipped when pypdf's text already
    has its cells in the same order (nothing to add);
  - the label is the line just above the table, read only across the table's own width
    (on a two-column page the other column's text would hide it); a one-cell first row
    is the label only when there is no line above;
  - a table is skipped when most of its words are not in pypdf's text for the page
    (rotated or mirrored text that pdfplumber reads backwards).
"""
import re

SEP = " | "                 # between the label and the cells; picker.py keeps such lines whole
HEADER_MAX_CHARS = 60       # a "header" cell longer than this is data
LABEL_MAX_CHARS = 120       # longest line above a table that is used as its label
LABEL_LOOK_UP = 40          # points above the table searched for the label line
MAX_ROW_CHARS = 700         # a row line is cut here (chunks are 800 characters)
MIN_KNOWN_WORDS = 0.5       # share of the table's words that must be in pypdf's page text

_ENUM = re.compile(r"^\(?\d{1,3}[a-z]?[.)]?$")
_WORD = re.compile(r"[A-Za-z]{4,}")


def _clean(text) -> str:
    text = " ".join(str(text or "").split())
    return text if re.search(r"[A-Za-z0-9]", text) else ""   # "____" or "□" is an empty cell


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _is_numbering(cells: list[str]) -> bool:
    """1, 2, 3 ... (rising): a row number, not data such as the 0/1 of a truth table."""
    if len(cells) < 2 or not all(_ENUM.match(c) for c in cells):
        return False
    nums = [int(re.sub(r"\D", "", c)) for c in cells]
    return nums[0] >= 1 and all(b > a for a, b in zip(nums, nums[1:]))


def table_lines(grid, label: str = "Table", page_text: str = "") -> list[str]:
    """Rows of cell texts -> one line per data row. page_text: pypdf's text for the page."""
    rows = [[_clean(c) for c in r] for r in grid]
    rows = [r for r in rows if any(r)]
    width = max((len(r) for r in rows), default=0)
    rows = [r + [""] * (width - len(r)) for r in rows]
    if rows and width >= 2 and sum(bool(c) for c in rows[0]) == 1 and len(rows) > 2:
        if label == "Table":                           # no title above the table: the row is its title
            label = next(c for c in rows[0] if c)      # e.g. "Truth table"
        rows = rows[1:]
    if len(rows) < 2 or width < 2:
        return []

    known = _flat(page_text)
    words = [w.lower() for r in rows for c in r for w in _WORD.findall(c)]
    if known and words and sum(w in known for w in words) < MIN_KNOWN_WORDS * len(words):
        return []                                      # text pdfplumber read backwards

    # Two columns are read as "name: value" pairs (a contact box, a list of notes); a header
    # row there would put "Name of the Officer:" in front of the phone number.
    has_header = width > 2 and not any(len(c) > HEADER_MAX_CHARS for c in rows[0])
    heads = rows[0] if has_header else [""] * width
    body: list[list[str]] = []
    for r in rows[1:] if has_header else rows:
        filled = sum(bool(c) for c in r)
        if body and not r[0] and filled <= width // 2:
            body[-1] = [f"{a}, {b}" if a and b and b != a else (a or b) for a, b in zip(body[-1], r)]
        elif body and not r[0] and has_header and body[-1][0]:
            body.append([body[-1][0]] + r[1:])          # merged cell: "single" also covers "65 or older" below it
        else:
            body.append(r)

    numbered = _is_numbering([r[0] for r in body if r[0]])
    if numbered and has_header:
        named = [h for h in heads if h]
        if len(named) == width - 1:
            heads = [""] + named                       # header cells sit over the text columns

    lines = []
    section = ""
    for r in body:
        if width > 2 and r[0] and not any(r[1:]):
            section = r[0]                             # a row such as "Others": names the rows below
            continue
        if not has_header and label == "Table" and known and _flat(" ".join(c for c in r if c)) in known:
            continue                                   # pypdf already has this row as it is, and no title to add
        cells, prefix = [], ""
        for i, (h, v) in enumerate(zip(heads, r)):
            if not v:
                continue
            if i == 0 and numbered:
                prefix = f"({v.strip('().')}) "
                continue
            cells.append(f"{h}: {v}" if h and h != v else v)
        if cells:
            joined = ": ".join(cells) if width == 2 else "; ".join(cells)
            lead = f"{section}; " if section else ""
            lines.append(f"{label}{SEP}{prefix}{lead}{joined}"[:MAX_ROW_CHARS])
    return lines


def _label_above(page, top: float, x0: float = 0, x1: float | None = None) -> str:
    """The last short line of text just above the table, without frame characters."""
    if top <= 1:
        return ""
    x1 = page.width if x1 is None else x1
    # Only the text above the table itself: on a two-column page, the other column's
    # text at the same height would otherwise end the line and hide the title.
    area = page.crop((max(0, x0), max(0, top - LABEL_LOOK_UP), min(page.width, x1), top))
    text = area.extract_text() or ""
    lines = [l.strip(" |│▶▷■□-") for l in text.splitlines() if l.strip(" |│▶▷■□-")]
    last = lines[-1] if lines else ""
    if len(last) > LABEL_MAX_CHARS or last[:1].islower() or last.endswith((".", ",", ";", ":")):
        return ""                                      # the end of a sentence, not a title
    return last


def page_table_lines(page, page_text: str) -> list[str]:
    """All row lines for one pdfplumber page."""
    out = []
    for table in page.find_tables():
        grid = table.extract()
        label = _label_above(page, table.bbox[1], table.bbox[0], table.bbox[2]) or "Table"
        out.extend(table_lines(grid, label, page_text))
    return out


def _table_range(job: tuple) -> dict[int, list[str]]:
    """Rows of pages [start, end) of one PDF. Runs in a worker process (src/workers.py)."""
    import pdfplumber
    path, start, end, texts = job
    out: dict[int, list[str]] = {}
    with pdfplumber.open(str(path)) as pdf:
        for i in range(start, min(end, len(pdf.pages))):
            lines = page_table_lines(pdf.pages[i], texts.get(i, ""))
            if lines:
                out[i] = lines
    return out


PAGES_PER_JOB = 8   # pages handed to a worker at a time: small enough to balance, large enough to pay


def read_tables(path, page_texts: dict[int, str]) -> dict[int, list[str]]:
    """{page index from 0: [row lines]} for a PDF. page_texts: pypdf's text per page index.
    Pages are independent, so with several CPU workers (src/workers.py) each reads a range of pages
    in its own process; the result is the same as reading them in order."""
    import pdfplumber   # imported here so the rest of the RAG works without it

    import os
    from progress import Progress
    import workers

    with pdfplumber.open(str(path)) as pdf:
        n = len(pdf.pages)
    progress = Progress(f"Reading tables in {os.path.basename(str(path))}", n, "pages")
    n_workers = min(workers.cpu_workers(), max(1, n // PAGES_PER_JOB))
    ranges = workers.split(n, max(1, -(-n // PAGES_PER_JOB)))
    jobs = [(str(path), a, b, {i: page_texts.get(i, "") for i in range(a, b)}) for a, b in ranges]
    result: dict[int, list[str]] = {}
    done = 0
    if n_workers <= 1:
        for job in jobs:
            result.update(_table_range(job))
            done += job[2] - job[1]
            progress.update(done)
        return result
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_table_range, job): job for job in jobs}
        for f in as_completed(futures):
            result.update(f.result())
            job = futures[f]
            done += job[2] - job[1]
            progress.update(done)
    return dict(sorted(result.items()))
