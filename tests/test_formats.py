"""Offline checks for the extra document types (src/formats.py). Sample files are made here.

    python tests/test_formats.py
"""
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chunker  # noqa: E402
import formats  # noqa: E402
import loader  # noqa: E402
import outline  # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if not ok and detail else ""))
    failed += not ok


CHAPTERS = [("Proximity Service", "A proximity service finds nearby places such as restaurants and gas stations."),
            ("Nearby Friends", "This chapter designs a feature that shows friends who are nearby, updated every few seconds."),
            ("Google Maps", "We design a simple version of Google Maps with routing and navigation.")]


def make_epub(path: Path, nav: bool = True) -> None:
    """A small EPUB 3 (nav document) or EPUB 2 (NCX) book with a cover and three chapters."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:'
                   'xmlns:container" version="1.0"><rootfiles><rootfile full-path="OEBPS/content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        items = ['<item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>']
        spine = ['<itemref idref="cover"/>']
        for i, (title, body) in enumerate(CHAPTERS, 1):
            items.append(f'<item id="c{i}" href="text/ch{i}.xhtml" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="c{i}"/>')
            z.writestr(f"OEBPS/text/ch{i}.xhtml", f"<html><head><title>x</title><style>p{{}}</style></head><body>"
                       f"<h1>Chapter {i}</h1><p>{body}</p><p>Design &amp; scale.</p></body></html>")
        z.writestr("OEBPS/cover.xhtml", "<html><body><img src='c.jpg'/></body></html>")
        if nav:
            items.append('<item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>')
            links = "".join(f'<li><a href="text/ch{i}.xhtml">{t}</a></li>' for i, (t, _) in enumerate(CHAPTERS, 1))
            z.writestr("OEBPS/nav.xhtml", f'<html><body><nav epub:type="toc"><ol>{links}</ol></nav></body></html>')
            toc = ""
        else:
            items.append('<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>')
            points = "".join(f'<navPoint id="n{i}"><navLabel><text>{t}</text></navLabel><content src="text/ch{i}.xhtml#s"/>'
                             f'</navPoint>' for i, (t, _) in enumerate(CHAPTERS, 1))
            z.writestr("OEBPS/toc.ncx", f'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>{points}</navMap></ncx>')
            toc = ' toc="ncx"'
        z.writestr("OEBPS/content.opf", f'<package xmlns="http://www.idpf.org/2007/opf" version="3.0"><manifest>'
                   f'{"".join(items)}</manifest><spine{toc}>{"".join(spine)}</spine></package>')


class Ix:
    def __init__(self, chunks):
        self.chunks = chunks


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    print("EPUB")
    for nav in (True, False):
        book = d / f"book{'3' if nav else '2'}.epub"
        make_epub(book, nav)
        docs, entry = loader.load_file(book)
        kind = "EPUB 3" if nav else "EPUB 2"
        check(f"{kind}: one piece per chapter, cover skipped, in reading order", entry["error"] is None and len(docs) == 3
              and "proximity service finds" in docs[0].page_content.lower(), entry)
        check(f"{kind}: cited by chapter and its title", docs[1].metadata["where"] == "chapter 2: Nearby Friends",
              docs[1].metadata.get("where"))
        check(f"{kind}: no style or markup in the text", "{" not in docs[0].page_content and "&amp;" not in
              docs[0].page_content and "Design & scale." in docs[0].page_content, docs[0].page_content)
        o = outline.outline(Ix(chunker.chunk_documents(docs)), book.name)
        check(f"{kind}: its own table of contents is the outline", o["how"] == "bookmarks"
              and [i["title"] for i in o["items"]] == [t for t, _ in CHAPTERS]
              and "Nearby Friends (chapter 2)" in outline.render(o), outline.render(o))
    bad = d / "locked.epub"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="c.opf"/></rootfiles></container>')
        z.writestr("c.opf", '<package><manifest><item id="a" href="a.xhtml"/></manifest><spine><itemref idref="a"/></spine></package>')
        z.writestr("a.xhtml", "\x00\x01 encrypted")
    _, entry = loader.load_file(bad)
    check("an EPUB without readable text reports an error, it does not stop the run", entry["error"] is not None, entry)

    print("HTML, ODT, PowerPoint")
    page = d / "page.html"
    page.write_text("<html><head><title>Tide notes</title><script>var x=1</script></head><body><nav>Home | About</nav>"
                    "<h2>High tide</h2><p>High tide comes twice a day.</p><table><tr><td>Port</td><td>Time</td></tr>"
                    "<tr><td>Dover</td><td>06:10</td></tr></table></body></html>")
    docs, _ = loader.load_file(page)
    t = docs[0].page_content
    check("HTML: text with headings and table cells, no script or menu", "High tide comes twice a day." in t
          and "Dover | 06:10" in t and "var x" not in t and "Home" not in t and docs[0].metadata["where"] == "Tide notes", t)
    odt = d / "notes.odt"
    with zipfile.ZipFile(odt, "w") as z:
        z.writestr("content.xml", '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
                   'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text>'
                   '<text:h>Budget</text:h><text:p>The budget is 40 dollars.</text:p><text:h>Travel</text:h>'
                   '<text:p>Trains leave at <text:span>noon</text:span>.</text:p></office:text></office:body></office:document-content>')
    docs, entry = loader.load_file(odt)
    check("ODT: one piece per heading, spans kept", entry["error"] is None and len(docs) == 2
          and docs[1].metadata["where"] == "Travel" and "Trains leave at noon." in docs[1].page_content, [x.page_content for x in docs])
    deck = d / "talk.pptx"
    a = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    with zipfile.ZipFile(deck, "w") as z:
        for i, words in [(1, ["Welcome", "Agenda for today"]), (2, ["Results", "Sales rose 12 percent"]), (10, ["Thanks"])]:
            paras = "".join(f"<a:p><a:r><a:t>{w}</a:t></a:r></a:p>" for w in words)
            z.writestr(f"ppt/slides/slide{i}.xml", f'<p:sld xmlns:p="x" {a}><p:cSld>{paras}</p:cSld></p:sld>')
    docs, _ = loader.load_file(deck)
    check("PowerPoint: one piece per slide, in slide order (10 after 2)", [x.metadata["where"] for x in docs]
          == ["slide 1", "slide 2", "slide 3"] and "Sales rose 12 percent" in docs[1].page_content
          and docs[2].page_content == "Thanks", [(x.metadata["where"], x.page_content) for x in docs])

    print("CSV")
    table = d / "prices.csv"
    table.write_text("Item,Price,Notes\n" + "".join(f"item {i},{i}.50,\n" for i in range(1, 91)))
    docs, _ = loader.load_file(table)
    check("CSV: rows written with their column names, empty cells left out", "Item: item 1; Price: 1.50"
          == docs[0].page_content.splitlines()[0], docs[0].page_content.splitlines()[0])
    check("CSV: 40 rows a piece, cited by rows", [x.metadata["where"] for x in docs] == ["rows 1-40", "rows 41-80", "rows 81-90"],
          [x.metadata["where"] for x in docs])
    semi = d / "eu.csv"
    semi.write_text("Land;Hauptstadt\nFrankreich;Paris\nItalien;Rom\n")
    docs, _ = loader.load_file(semi)
    check("CSV with semicolons is read too", "Land: Italien; Hauptstadt: Rom" in docs[0].page_content, docs[0].page_content)

    print("Kindle and pictures")
    mobi = d / "book.azw3"
    mobi.write_bytes(b"BOOKMOBI not really")
    real = formats.ebook_convert
    formats.ebook_convert = lambda: None
    _, entry = loader.load_file(mobi)
    check("Kindle book without calibre: says how to install it", "brew install --cask calibre" in (entry["error"] or ""), entry)

    fake = d / "ebook-convert"   # stands in for calibre: copies a prepared EPUB to the output path
    make_epub(d / "converted.epub")
    fake.write_text(f"#!/bin/sh\ncp {d / 'converted.epub'} \"$2\"\n")
    fake.chmod(0o755)
    formats.ebook_convert = lambda: str(fake)
    formats.CACHE = d / "converted-cache"
    docs, entry = loader.load_file(mobi)
    check("Kindle book with calibre: converted to EPUB and read", entry["error"] is None and len(docs) == 3
          and docs[0].metadata["source"] == str(mobi) and any(formats.CACHE.glob("*/*.epub")), entry)
    fake.write_text("#!/bin/sh\necho 'This book is locked by DRM' >&2\nexit 1\n")
    shutil.rmtree(formats.CACHE)
    _, entry = loader.load_file(mobi)
    check("a copy-protected Kindle book: says so", "copy-protected" in (entry["error"] or ""), entry)
    formats.ebook_convert = real
    check("every new type is found in a folder", {p.suffix for p in loader.supported_files(str(d))}
          >= {".epub", ".html", ".odt", ".pptx", ".csv", ".azw3"})
    for name in ("scan.png", "scan.jpg", "scan.tiff", "book.mobi", "book.azw", "notes.tsv", "page.xhtml"):
        check(f"{name} is a supported type", Path(name).suffix in loader.SUPPORTED)

print("\nall passed" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
