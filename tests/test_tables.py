"""Offline checks for src/tables.py (row lines) and the picker's handling of them.
No Ollama and no PDF needed:  python tests/test_tables.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from picker import is_table_row, split_units  # noqa: E402
from tables import table_lines  # noqa: E402

failures = 0


def check(name, got, want):
    global failures
    ok = got == want
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"      got:  {got}\n      want: {want}")


# 1. A schedule: header row, one data row, a wrapped cell under the last column.
check("header on every cell, wrapped cell joined",
      table_lines([["Registration Opens", "Deadline", "Start"],
                   ["Sep. 1 2026", "Oct. 1 2026", "Term 1"],
                   ["", "", "Term 2"]], "SCHEDULE"),
      ["SCHEDULE | Registration Opens: Sep. 1 2026; Deadline: Oct. 1 2026; Start: Term 1, Term 2"])

# 2. Numbered comparison table: the header has one cell fewer and sits over the text columns.
check("row numbers become a prefix, headers shift over them",
      table_lines([["Metals", "", "Semiconductors", "Insulators"],
                   ["1", "many", "few", "none"],
                   ["2", "low", "mid", "high"]], "T"),
      ["T | (1) Metals: many; Semiconductors: few; Insulators: none",
       "T | (2) Metals: low; Semiconductors: mid; Insulators: high"])

# 3. Truth table: with no title above the table, a title row becomes the label; 0/1 values are
# data, not row numbers. With a title above, the title wins and the one-cell row is dropped
# (IRS Publication 501, Table 7: an instruction box above the chart is not its title).
check("title row is the label, 0 and 1 stay data",
      table_lines([["Truth table", "", ""], ["A", "B", "A+B"], ["0", "0", "0"], ["1", "1", "1"]]),
      ["Truth table | A: 0; B: 0; A+B: 0", "Truth table | A: 1; B: 1; A+B: 1"])
check("a title above the table wins over a one-cell first row",
      table_lines([["Check the boxes below.", "", ""], ["A", "B", "A+B"], ["0", "0", "0"], ["1", "1", "1"]],
                  "Table 7. Chart for blind people"),
      ["Table 7. Chart for blind people | A: 0; B: 0; A+B: 0", "Table 7. Chart for blind people | A: 1; B: 1; A+B: 1"])

# 4. Two columns: name: value pairs, no header.
check("two columns are name: value",
      table_lines([["Name", "Mr. A"], ["Phone", "+1 555"]], "Contact"),
      ["Contact | Name: Mr. A", "Contact | Phone: +1 555"])

# 5. Two-column rows already in pypdf's text in the same order are skipped, unless the table
# has a title: then the row line adds the title, which pypdf's line lacks.
check("rows pypdf already has are skipped",
      table_lines([["Note 1", "Keep it."], ["Note 2", "New text."]], "Table", "Note 1 Keep it.\nsomething else"),
      ["Table | Note 2: New text."])
check("with a title, rows pypdf already has are kept",
      table_lines([["Single", "$15,750"], ["Head of household", "23,625"]], "Table 6. Chart for most people",
                  "Single $15,750\nHead of household 23,625"),
      ["Table 6. Chart for most people | Single: $15,750", "Table 6. Chart for most people | Head of household: 23,625"])

# 6. A section row names the rows below it.
check("section row leads the rows below",
      table_lines([["Category", "Members", "Type"], ["Others", "", ""],
                   ["as at 2026", "120", "Standard"]], "B"),
      ["B | Others; Category: as at 2026; Members: 120; Type: Standard"])

# 6b. A merged first cell: the rows below it share its value.
check("merged first cell is repeated on the rows it covers",
      table_lines([["Plan", "Age", "Price"], ["Basic", "under 65", "10"], ["", "65 or older", "8"]], "P"),
      ["P | Plan: Basic; Age: under 65; Price: 10", "P | Plan: Basic; Age: 65 or older; Price: 8"])

# 7. Mirrored text (words not in pypdf's page text) is skipped.
check("table whose words pypdf does not have is skipped",
      table_lines([["eeF dexiF", "latipaC"], ["oiranecS", "tnuomA"]], "x", "Fixed Fee Capital Scenario Amount"),
      [])

# 8. Underscores and boxes are empty cells; a table needs 2 rows with text.
check("blank form lines give nothing",
      table_lines([["Signature", "____"], ["", "□"]], "x"), [])

# 9. Picker: a row line is one unit, the text around it is split as before.
text = ("Some intro sentence that ends here.\n"
        "ANNUAL | Renewal Date: Mar. 1 2027 (5:00 PM, UTC); Price Change: Apr. 1 2027\n"
        "The next paragraph starts here and goes on.")
check("picker keeps the row whole and apart",
      split_units(text),
      ["Some intro sentence that ends here.",
       "ANNUAL | Renewal Date: Mar. 1 2027 (5:00 PM, UTC); Price Change: Apr. 1 2027",
       "The next paragraph starts here and goes on."])

# 10. Picker: ordinary pypdf lines with a bar are not rows.
check("pypdf frame line is not a row", is_table_row("|  ANNUAL  |"), False)
check("pypdf line with a bar but no name: value is not a row", is_table_row("Page 3 | Chapter 14"), False)

# 11. Prefilter (config.TABLE_PREFILTER): same rows, fewer pages parsed. Uses the public IRS PDF.
P501 = Path(__file__).resolve().parent / "public" / "p501.pdf"
try:
    import pypdfium2  # noqa: F401
    import pdfplumber  # noqa: F401
    have_libs = True
except ImportError:
    have_libs = False
if have_libs and P501.exists():
    import config
    import loader
    import tables
    from pypdf import PdfReader
    texts = {i: p.extract_text() or "" for i, p in enumerate(PdfReader(str(P501)).pages)}
    config.TABLE_PREFILTER = False
    every = tables.read_tables(P501, texts)
    config.TABLE_PREFILTER = True
    filtered = tables.read_tables(P501, texts)
    check("prefilter: the same table rows as reading every page", filtered == every, True)
    cand = tables.candidate_pages(P501)
    check("prefilter: every page with a table is a candidate", set(every) <= set(cand), True)
    check("prefilter: most pages are skipped", len(cand) < len(texts) / 2, True)
    loader.PDF_TEXT = "pdfium"
    docs, _ = loader._load_pdf(P501)
    check("pdfium text: one document per page, metadata as before",
          (len(docs), sorted(docs[0].metadata)), (31, ["page", "page_label", "source", "total_pages"]))
    check("pdfium text: hyphenation mark removed and words joined",
          any("\ufffe" in d.page_content for d in docs) or "\r" in docs[3].page_content, False)
    check("pdfium text: table rows still appended", sum(d.metadata.get("table_rows", 0) for d in docs), 40)
    loader.PDF_TEXT = "pypdf"
else:
    print("SKIP  prefilter and pdfium text (pdfplumber, pypdfium2 or tests/public/p501.pdf missing)")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
