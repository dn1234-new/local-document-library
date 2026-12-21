"""Readers for document types beyond PDF, Word, text and Markdown (used by src/loader.py).

All of them use only Python's standard library, so nothing new is installed and no licence changes:

  .epub              each chapter (the book's reading order); cited as "chapter 3: <title>"
  .html .htm .xhtml  the page's text; cited by section heading
  .odt               OpenDocument text (LibreOffice, Google Docs export), by heading
  .pptx              PowerPoint, one piece per slide, cited as "slide 5"
  .csv .tsv          rows written out with their column names, 40 rows a piece, cited as "rows 41-80"
  .png .jpg .jpeg .tif .tiff   a scanned page as a picture, read by Tesseract OCR (as for scanned PDFs)
  .mobi .azw .azw3   Kindle books without copy protection, converted to EPUB by calibre's ebook-convert
                     when it is installed (`brew install --cask calibre`), then read as EPUB.
                     Copy-protected books cannot be read; nothing here removes protection.

Each piece is a Document with metadata "page" (0-based piece number, so the usual code works) and
"where" (how answers cite it). epub_toc() gives an EPUB's own table of contents for src/outline.py.
"""
import csv
import hashlib
import html
import io
import posixpath
import re
import shutil
import subprocess
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

from langchain_core.documents import Document

EPUB = {".epub"}
HTML = {".html", ".htm", ".xhtml"}
ODT = {".odt"}
PPTX = {".pptx"}
TABLE = {".csv", ".tsv"}
IMAGE = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
KINDLE = {".mobi", ".azw", ".azw3"}
SUPPORTED = EPUB | HTML | ODT | PPTX | TABLE | IMAGE | KINDLE
CSV_ROWS = 40
CACHE = Path(__file__).resolve().parents[1] / "index_store" / "converted"


# ---------- HTML to text ----------

class _Text(HTMLParser):
    """Visible text with paragraph breaks; headings kept as their own lines and recorded."""
    BLOCK = {"p", "div", "section", "article", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6",
             "blockquote", "pre", "table", "ul", "ol", "dd", "dt", "figcaption", "header", "footer"}
    SKIP = {"script", "style", "head", "nav", "svg", "math"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.headings, self._skip, self._head, self.title = [], [], 0, None, ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK:
            self.parts.append("\n")
        if re.fullmatch(r"h[1-3]", tag):
            self._head = []
        if tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False
        if re.fullmatch(r"h[1-3]", tag) and self._head is not None:
            text = " ".join("".join(self._head).split())
            if text:
                self.headings.append(text)
            self._head = None
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        self.parts.append(data)
        if self._head is not None:
            self._head.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        lines = [" ".join(x.split()).strip(" |") for x in raw.split("\n")]
        out, blank = [], False
        for x in lines:
            if x:
                out.append(x)
                blank = False
            elif not blank and out:
                out.append("")
                blank = True
        return "\n".join(out).strip()


def html_text(markup: str) -> tuple[str, str]:
    """(text, title): the page title, else its first heading."""
    p = _Text()
    p.feed(markup)
    p.close()
    return p.text(), " ".join((p.title or (p.headings[0] if p.headings else "")).split())


def _piece(path: Path, n: int, text: str, where: str) -> Document:
    return Document(page_content=text, metadata={"source": str(path), "page": n, "where": where})


# ---------- EPUB ----------

def _epub_parts(z: zipfile.ZipFile) -> tuple[str, list[str], dict]:
    """(OPF folder, spine hrefs in reading order, manifest {id: (href, media type, properties)})."""
    container = ET.fromstring(z.read("META-INF/container.xml"))
    opf = next(e.get("full-path") for e in container.iter() if e.tag.endswith("rootfile"))
    base = posixpath.dirname(opf)
    root = ET.fromstring(z.read(opf))
    manifest = {e.get("id"): (posixpath.normpath(posixpath.join(base, e.get("href", ""))), e.get("media-type", ""),
                              e.get("properties", "")) for e in root.iter() if e.tag.endswith("item")}
    spine = [manifest[e.get("idref")][0] for e in root.iter() if e.tag.endswith("itemref") and e.get("idref") in manifest]
    spine_el = next((e for e in root.iter() if e.tag.endswith("spine")), None)
    manifest["__ncx__"] = manifest.get(spine_el.get("toc")) if spine_el is not None and spine_el.get("toc") else None
    return base, spine, manifest


def load_epub(path: Path) -> list[Document]:
    out = []
    with zipfile.ZipFile(path) as z:
        _, spine, _ = _epub_parts(z)
        titles = {href: title for title, href in epub_toc_hrefs(z)}
        for href in spine:
            try:
                text, title = html_text(z.read(href).decode("utf-8", "replace"))
            except KeyError:
                continue
            if len(text) < 20:   # cover images, blank pages
                continue
            n = len(out)
            title = titles.get(href) or title
            out.append(_piece(path, n, text, f"chapter {n + 1}" + (f": {title}" if title else "")))
    if not out:
        raise ValueError("no readable text in this EPUB (it may be copy-protected)")
    return out


def epub_toc_hrefs(z: zipfile.ZipFile) -> list[tuple[str, str]]:
    """[(title, spine href)] from the EPUB 3 nav document or the EPUB 2 NCX."""
    _, _, manifest = _epub_parts(z)
    nav = next((v for k, v in manifest.items() if k != "__ncx__" and v and "nav" in (v[2] or "").split()), None)
    out = []
    if nav:
        base = posixpath.dirname(nav[0])
        for m in re.finditer(r'<a[^>]*href="([^"#]*)[^"]*"[^>]*>(.*?)</a>', z.read(nav[0]).decode("utf-8", "replace"), re.S):
            title = " ".join(html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).split())
            if title and m.group(1):
                out.append((title, posixpath.normpath(posixpath.join(base, m.group(1)))))
    ncx = manifest.get("__ncx__")
    if not out and ncx:
        base = posixpath.dirname(ncx[0])
        root = ET.fromstring(z.read(ncx[0]))
        for point in root.iter():
            if not point.tag.endswith("navPoint"):
                continue
            label = next((" ".join("".join(t.itertext()).split()) for t in point if t.tag.endswith("navLabel")), "")
            src = next((c.get("src", "") for c in point if c.tag.endswith("content")), "")
            if label and src:
                out.append((label, posixpath.normpath(posixpath.join(base, src.split("#")[0]))))
    return out


def epub_toc(path: Path) -> list[dict]:
    """The EPUB's own contents for src/outline.py: [{title, level, page, where}] (page = piece number + 1)."""
    try:
        with zipfile.ZipFile(path) as z:
            hrefs = epub_toc_hrefs(z)
            _, spine, _ = _epub_parts(z)
            readable = [h for h in spine if len(html_text(z.read(h).decode("utf-8", "replace"))[0]) >= 20]
    except (KeyError, zipfile.BadZipFile, ET.ParseError, StopIteration):
        return []
    out = []
    for title, href in hrefs:
        n = readable.index(href) if href in readable else None
        out.append({"title": title, "level": 1, "page": n + 1 if n is not None else None,
                    "where": f"chapter {n + 1}" if n is not None else None})
    return out


# ---------- HTML, ODT, PowerPoint ----------

def load_html(path: Path) -> list[Document]:
    text, title = html_text(path.read_text(encoding="utf-8", errors="replace"))
    return [_piece(path, 0, text, title or path.name)]


def load_odt(path: Path) -> list[Document]:
    ns = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("content.xml"))
    out, lines, heading = [], [], ""

    def flush():
        if any(x.strip() for x in lines):
            out.append(_piece(path, len(out), "\n".join(lines).strip(), heading or f"part {len(out) + 1}"))
    for el in root.iter():
        if el.tag == ns + "h":
            flush()
            lines, heading = [], " ".join("".join(el.itertext()).split())
            lines.append(heading)
        elif el.tag == ns + "p":
            lines.append(" ".join("".join(el.itertext()).split()))
    flush()
    return out


def load_pptx(path: Path) -> list[Document]:
    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        names = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                       key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[1]).group(1)))
        out = []
        for i, name in enumerate(names):
            root = ET.fromstring(z.read(name))
            paras = [" ".join("".join(t.text or "" for t in p.iter(a + "t")).split()) for p in root.iter(a + "p")]
            text = "\n".join(x for x in paras if x)
            if text:
                out.append(Document(page_content=text, metadata={"source": str(path), "page": i,
                                                                 "where": f"slide {i + 1}"}))
    return out


# ---------- CSV ----------

def load_table(path: Path) -> list[Document]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
    rows = [r for r in csv.reader(io.StringIO(raw), dialect) if any(c.strip() for c in r)]
    if not rows:
        return []
    head = [h.strip() or f"column {i + 1}" for i, h in enumerate(rows[0])]
    out = []
    for start in range(1, len(rows), CSV_ROWS):
        part = rows[start:start + CSV_ROWS]
        lines = ["; ".join(f"{head[i] if i < len(head) else f'column {i + 1}'}: {v.strip()}"
                           for i, v in enumerate(r) if v.strip()) for r in part]
        out.append(_piece(path, len(out), "\n".join(lines),
                          f"rows {start}-{start + len(part) - 1}"))
    return out


# ---------- pictures ----------

def load_image(path: Path) -> list[Document]:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as err:
        raise ValueError(f"reading pictures needs Tesseract OCR (pip install pytesseract): {err}")
    with Image.open(path) as im:
        frames, n = [], getattr(im, "n_frames", 1)
        for i in range(n):   # a multi-page TIFF
            im.seek(i)
            text = pytesseract.image_to_string(im.convert("RGB")).strip()
            if text:
                frames.append(Document(page_content=text, metadata={"source": str(path), "page": i,
                                                                    "where": f"page {i + 1}"}))
    return frames


# ---------- Kindle ----------

def ebook_convert() -> str | None:
    """calibre's converter, if installed (on a Mac inside calibre.app)."""
    return shutil.which("ebook-convert") or next(
        (str(p) for p in [Path("/Applications/calibre.app/Contents/MacOS/ebook-convert")] if p.exists()), None)


def converted_dir(folder) -> Path:
    """Where converted copies of one document folder's books are kept (deleted with its user)."""
    return CACHE / hashlib.sha256(str(Path(folder).resolve()).encode("utf-8")).hexdigest()[:16]


def kindle_as_epub(path: Path) -> Path:
    """A Kindle book converted to EPUB once (kept by content hash in index_store/converted/<folder>/)."""
    tool = ebook_convert()
    if not tool:
        raise ValueError("Kindle books are read by converting them with calibre, which is not installed "
                         "(macOS: brew install --cask calibre)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    home = converted_dir(path.parent)
    out = home / f"{digest}.epub"
    if not out.exists():
        home.mkdir(parents=True, exist_ok=True)
        tmp = home / f"{digest}.tmp.epub"
        run = subprocess.run([tool, str(path), str(tmp)], capture_output=True, text=True, timeout=900)
        if run.returncode != 0 or not tmp.exists():
            why = (run.stderr or run.stdout).strip().splitlines()[-1:] or ["conversion failed"]
            if "DRM" in (run.stderr + run.stdout):
                why = ["the book is copy-protected (DRM) and cannot be read"]
            raise ValueError(f"could not convert this Kindle book: {why[0]}")
        tmp.replace(out)
    return out


def load_kindle(path: Path) -> list[Document]:
    docs = load_epub(kindle_as_epub(path))
    for d in docs:
        d.metadata["source"] = str(path)
    return docs


def load(path: Path) -> list[Document]:
    s = path.suffix.lower()
    if s in EPUB:
        return load_epub(path)
    if s in HTML:
        return load_html(path)
    if s in ODT:
        return load_odt(path)
    if s in PPTX:
        return load_pptx(path)
    if s in TABLE:
        return load_table(path)
    if s in IMAGE:
        return load_image(path)
    if s in KINDLE:
        return load_kindle(path)
    raise ValueError(f"Unsupported file type: {path}")
