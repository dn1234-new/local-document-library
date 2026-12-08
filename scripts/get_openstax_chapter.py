"""Make the OpenStax test document (Chapter 6, Operating Systems) from the full book.

The chapter is not shipped in this repository because the book is licensed CC BY-NC-SA 4.0.
Download "Introduction to Computer Science" (OpenStax, Rice University) as a PDF from
openstax.org, then run:

    python scripts/get_openstax_chapter.py path/to/the-book.pdf publictest/

It writes publictest/openstax-intro-cs-ch6-operating-systems.pdf: the 58 pages from the
chapter opening (the page with "Figure 6.1") to the end of the chapter review, which is
the file the question sets in tests/public/ were written for.
"""
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter

PAGES = 58
START_TEXT = "Figure 6.1"
NAME = "openstax-intro-cs-ch6-operating-systems.pdf"

if len(sys.argv) != 3:
    sys.exit(__doc__)
book, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
reader = PdfReader(book)
start = next((i for i, p in enumerate(reader.pages)
              if START_TEXT in (p.extract_text() or "") and "Chapter Outline" in (p.extract_text() or "")), None)
if start is None:
    sys.exit(f"Could not find the Chapter 6 opening page ('{START_TEXT}') in {book}.")
writer = PdfWriter()
for p in reader.pages[start:start + PAGES]:
    writer.add_page(p)
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / NAME, "wb") as f:
    writer.write(f)
print(f"Wrote {out_dir / NAME}: book PDF pages {start + 1} to {start + PAGES}.")
