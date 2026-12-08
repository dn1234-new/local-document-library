"""Web import: save web pages into a collection so they are searched and cited like its documents.

Uses the Scrapling library (BSD-3) for fetching: `pip install "scrapling[rag]"`. Only its plain
HTTP fetcher is used. No browser, no stealth mode, no Cloudflare solving.

    python src/webimport.py add physics https://example.edu/notes/transistors
    python src/webimport.py crawl physics https://example.edu/notes/ 10
    python src/webimport.py refresh physics
    python src/webimport.py list physics
In the tutor, the chat (Open WebUI) and src/skills.py the same is /library ... (or /web-import ...);
python src/project.py add <project> <url> adds a page too.

Each page is saved as collections/<name>/web/<host>-<path>.md with a header:
    ---
    source_url: https://...
    title: ...
    fetched: 2026-12-06
    ---
The loader reads that header, so answers cite the URL and the date it was fetched, and the
page is indexed at the next question like any other document. Pages are untrusted text: stored
and quoted as data, never followed as instructions.

Safety defaults (constants below):
  - http/https only; addresses on this computer or the local network are refused
  - robots.txt is obeyed (if it cannot be read, nothing is fetched from that site)
  - at most one request every 2 seconds to the same site
  - a crawl stays on one site, under the start page's folder, at most 20 pages, and shows
    the list of pages before fetching them
  - pages over 3 MB, non-HTML pages, and pages with almost no text (they need JavaScript)
    are not saved
A page the user asks for by name is fetched after a yes; pages that the study guide or the tutor
found with a web search are added automatically unless config.AUTO_WEB is off.

Undo, remove and the list of sources are in src/sources.py (the library's "sources in" layer):
every save here is recorded there, so `undo` reverses it.
"""
import hashlib
import ipaddress
import logging
import re
import socket
import sys
import time
import urllib.parse
import urllib.robotparser
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import sources  # noqa: E402

WEB_FOLDER = "web"
DELAY_SECONDS = 2.0          # between two requests to the same site
MAX_CRAWL_PAGES = 20
MAX_PAGE_BYTES = 3_000_000
MIN_TEXT_CHARS = 200         # less text than this: the page probably needs JavaScript
MAX_TEXT_CHARS = 300_000     # longer pages are cut (with a note in the file)
TIMEOUT = 30
USER_AGENT_NOTE = "rag-webimport"   # the name checked against robots.txt rules

SLEEP = time.sleep          # replaced in tests
_last_request: dict[str, float] = {}
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}


class WebImportError(Exception):
    pass


# ---------- checks ----------

def check_url(url: str, resolve: Callable[[str], list[str]] | None = None) -> str:
    """The URL, normalised, or WebImportError with the reason."""
    u = urllib.parse.urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise WebImportError("only http:// and https:// web addresses can be imported")
    if u.username or u.password:
        raise WebImportError("addresses with a user name or password are not allowed")
    host = u.hostname
    resolve = resolve or (lambda h: [ai[4][0] for ai in socket.getaddrinfo(h, None)])
    try:
        addresses = resolve(host)
    except OSError as err:
        raise WebImportError(f"cannot find the site {host} ({err})")
    for a in addresses:
        ip = ipaddress.ip_address(a.split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise WebImportError(f"{host} is an address on this computer or a local network ({a}); refused")
    return urllib.parse.urlunparse(u._replace(fragment=""))


def _wait_turn(host: str, sleep=None) -> None:
    sleep = sleep or SLEEP
    gap = time.time() - _last_request.get(host, 0)
    if gap < DELAY_SECONDS:
        sleep(DELAY_SECONDS - gap)
    _last_request[host] = time.time()


def _quiet_scrapling() -> None:
    """Scrapling logs every request at INFO ("Fetched (200) <GET ...>"); keep only warnings."""
    logging.getLogger("scrapling").setLevel(logging.WARNING)


def _fetch(url: str):
    """One GET with Scrapling's plain HTTP fetcher. Every request (pages, robots.txt, refresh, crawl)
    goes through here, so every one is checked: an address on this computer or a local network is
    refused before connecting, and again if a redirect ends there."""
    check_url(url)
    try:
        from scrapling.fetchers import Fetcher
    except ImportError as err:
        raise WebImportError(f'Scrapling is not installed ({err}). Install it with:  pip install "scrapling[rag]"')
    _quiet_scrapling()
    r = Fetcher.get(url, timeout=TIMEOUT, follow_redirects="safe", retries=1)
    final = str(getattr(r, "url", "") or url)
    if final != url:
        check_url(final)
    return r


def robots_allows(url: str, fetch=None, sleep=None) -> bool:
    fetch = fetch or _fetch
    u = urllib.parse.urlparse(url)
    site = f"{u.scheme}://{u.netloc}"
    if site not in _robots:
        _wait_turn(u.netloc, sleep)
        parser = urllib.robotparser.RobotFileParser()
        try:
            r = fetch(site + "/robots.txt")
            if r.status in (401, 403):
                parser = None            # the site refuses robots.txt: treat as "do not fetch"
            elif r.status >= 400:
                parser.parse([])         # no robots.txt: everything is allowed
            else:
                parser.parse(r.body.decode("utf-8", "replace").splitlines())
        except WebImportError:
            raise
        except Exception:
            parser = None                # unreachable: do not fetch
        _robots[site] = parser
    parser = _robots[site]
    return parser is not None and parser.can_fetch(USER_AGENT_NOTE, url)


# ---------- turning a response into a document ----------

def page_markdown(response) -> tuple[str, str]:
    """(title, markdown of the main content). Prefers <main>, then <article>, then <body>.
    Scrapling removes scripts, styles and hidden text before converting."""
    title = (response.css("title::text").get() or "").strip()
    title = " ".join(str(title).split())[:200]
    for selector in ("main", "article", "[role=main]"):
        if response.css(selector):
            text = response.markdown(css_selector=selector)
            if len(text.strip()) >= MIN_TEXT_CHARS:
                return title, _tidy(text)
    return title, _tidy(response.markdown(main_content_only=True))


_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_NOTE = re.compile(r"\[\[[^\]]{1,12}\]\]\([^)]*\)")      # footnote markers like [[1]](#cite_note-1)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def link_heavy(line: str) -> bool:
    """A line that is a menu, a navigation box ("v t e") or a list of related links, not text.
    Three or more one-letter links, three or more bulleted links, or five or more links with
    fewer than a quarter of the words outside them."""
    texts = _LINK.findall(line)
    if len(texts) < 2:
        return False
    if sum(len(t.strip()) <= 1 for t in texts) >= 3 or len(re.findall(r"\* \[", line)) >= 3:
        return True
    words = lambda t: len(re.findall(r"[^\W\d_]{2,}", t))
    return len(texts) >= 5 and words(_LINK.sub(" ", line)) < 0.25 * max(1, words(_LINK.sub(r"\1", line)))


def plain_links(text: str) -> str:
    """Keep the words, drop the addresses: [text](address) -> text; images and footnote marks go."""
    return _LINK.sub(r"\1", _IMAGE.sub("", _NOTE.sub("", text)))


def _tidy(md: str) -> str:
    """Menus and link lists are dropped, links become plain words (the page address is in the header)."""
    lines = [plain_links(line).rstrip() for line in md.replace("\r", "").splitlines() if not link_heavy(line)]
    lines = [line for line in lines if line.strip(" |-*")]       # rows left empty
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def file_name(url: str) -> str:
    u = urllib.parse.urlparse(url)
    host = (u.hostname or "site").removeprefix("www.")
    path = re.sub(r"\.(html?|php|aspx?)$", "", u.path.strip("/"), flags=re.I)
    slug = re.sub(r"[^a-z0-9]+", "-", f"{path} {u.query}".lower()).strip("-")[:60].strip("-")
    return f"{host}-{slug or 'home'}.md"


def make_document(url: str, title: str, text: str, fetched: str | None = None) -> str:
    cut = ""
    if len(text) > MAX_TEXT_CHARS:
        text, cut = text[:MAX_TEXT_CHARS], "\n\n(The page was longer; the rest was not saved.)"
    title = title.replace("\n", " ")
    return (f"---\nsource_url: {url}\ntitle: {title}\nfetched: {fetched or time.strftime('%Y-%m-%d')}\n---\n\n"
            f"{text}{cut}\n")


def read_header(text: str) -> dict | None:
    """The header of a saved web page: {source_url, title, fetched}, or None for other files."""
    m = re.match(r"^---\nsource_url: (.+)\ntitle: (.*)\nfetched: (.+)\n---\n", text)
    return {"source_url": m.group(1).strip(), "title": m.group(2).strip(), "fetched": m.group(3).strip()} if m else None


def body_hash(text: str) -> str:
    return hashlib.sha1(re.sub(r"^---\n.*?\n---\n", "", text, count=1, flags=re.S).encode()).hexdigest()


# ---------- actions ----------

def get_page(url: str, fetch=None, sleep=None) -> tuple[str, str, str]:
    """(final url, title, markdown) for one allowed page, or WebImportError."""
    if not robots_allows(url, fetch, sleep):
        raise WebImportError(f"the site's robots.txt does not allow fetching {url} (or it could not be read)")
    _wait_turn(urllib.parse.urlparse(url).netloc, sleep)
    try:
        r = (fetch or _fetch)(url)
    except WebImportError:
        raise
    except Exception as err:
        raise WebImportError(f"could not fetch {url}: {type(err).__name__}: {str(err)[:200]}")
    if r.status >= 400:
        raise WebImportError(f"{url} returned HTTP {r.status}")
    ctype = str((r.headers or {}).get("content-type") or (r.headers or {}).get("Content-Type") or "text/html")
    if "html" not in ctype.lower():
        raise WebImportError(f"{url} is not a web page ({ctype}); save files such as PDFs with project.py add")
    if len(r.body) > MAX_PAGE_BYTES:
        raise WebImportError(f"{url} is larger than {MAX_PAGE_BYTES // 1_000_000} MB")
    title, text = page_markdown(r)
    if len(text) < MIN_TEXT_CHARS:
        raise WebImportError(f"{url} has almost no text without JavaScript, so it was not saved")
    return str(getattr(r, "url", "") or url), title, text


def save_page(folder: Path, url: str, title: str, text: str, auto: bool = False, why: str = "") -> Path:
    web = folder / WEB_FOLDER
    web.mkdir(exist_ok=True)
    target = web / file_name(url)
    n = 2
    while target.exists():
        head = read_header(target.read_text(encoding="utf-8", errors="replace"))
        if head and head["source_url"] == url:
            break                                  # the same page again: replace it
        target = web / f"{file_name(url)[:-3]}-{n}.md"
        n += 1
    mark = f" ({sources.AUTO_MARK}{': ' + why if why else ''})" if auto else ""
    sources.write_text(folder, target, make_document(url, title, text),
                       f"Web page{mark}: {title or url} ({url}), fetched {time.strftime('%Y-%m-%d')}")
    return target


def add_page(folder: Path, url: str, fetch=None, sleep=None, auto: bool = False, why: str = "") -> Path:
    """Fetch and save one page (recorded for undo). Returns the saved file."""
    final, title, text = get_page(url, fetch, sleep)
    with sources.recording(folder, "add", url):
        return save_page(folder, url, title, text, auto, why)


def add(folder: Path, url: str, fetch=None, sleep=None, auto: bool = False) -> str:
    path = add_page(folder, url, fetch, sleep, auto)
    text = path.read_text(encoding="utf-8", errors="replace")
    head = read_header(text) or {}
    return f"Saved {path.relative_to(folder.parent)} ({len(text)} characters): {head.get('title') or url}"


def links_under(response, start: str) -> list[str]:
    """Links on the start page to pages on the same site under the start page's folder."""
    s = urllib.parse.urlparse(start)
    base = s.path if s.path.endswith("/") else s.path.rsplit("/", 1)[0] + "/"
    out, seen = [], {start.rstrip("/")}
    for href in response.css("a::attr(href)").getall():
        u = urllib.parse.urlparse(urllib.parse.urljoin(start, str(href)))._replace(fragment="")
        if u.scheme not in ("http", "https") or u.netloc != s.netloc or not u.path.startswith(base):
            continue
        if re.search(r"\.(pdf|zip|jpe?g|png|gif|svg|mp4|mp3|docx?|xlsx?|pptx?)$", u.path, re.I):
            continue
        link = urllib.parse.urlunparse(u)
        if link.rstrip("/") not in seen:
            seen.add(link.rstrip("/"))
            out.append(link)
    return out


def crawl_plan(url: str, limit: int, fetch=None, sleep=None) -> list[str]:
    """The pages a crawl would save: the start page, then links under it, at most `limit`."""
    limit = max(1, min(limit, MAX_CRAWL_PAGES))
    if not robots_allows(url, fetch, sleep):
        raise WebImportError(f"the site's robots.txt does not allow fetching {url} (or it could not be read)")
    _wait_turn(urllib.parse.urlparse(url).netloc, sleep)
    r = (fetch or _fetch)(url)
    if r.status >= 400:
        raise WebImportError(f"{url} returned HTTP {r.status}")
    return [url] + [l for l in links_under(r, url) if robots_allows(l, fetch, sleep)][:limit - 1]


def crawl(folder: Path, urls: list[str], fetch=None, sleep=None) -> list[str]:
    report = []
    with sources.recording(folder, "crawl", urls[0] if urls else ""):
        for u in urls[:MAX_CRAWL_PAGES]:
            try:
                report.append(add(folder, u, fetch, sleep))
            except WebImportError as err:
                report.append(f"Skipped: {err}")
    return report


def saved_pages(folder: Path) -> list[tuple[Path, dict]]:
    out = []
    for p in sorted((folder / WEB_FOLDER).glob("*.md")) if (folder / WEB_FOLDER).is_dir() else []:
        head = read_header(p.read_text(encoding="utf-8", errors="replace"))
        if head:
            out.append((p, head))
    return out


def refresh(folder: Path, fetch=None, sleep=None) -> list[str]:
    """Fetch every saved page again; rewrite only the ones whose text changed."""
    with sources.recording(folder, "refresh", folder.name):
        return _refresh(folder, fetch, sleep)


def _refresh(folder: Path, fetch=None, sleep=None) -> list[str]:
    report = []
    for path, head in saved_pages(folder):
        try:
            _, title, text = get_page(head["source_url"], fetch, sleep)
        except WebImportError as err:
            report.append(f"{path.name}: not refreshed ({err}); the saved copy is kept")
            continue
        new = make_document(head["source_url"], title or head["title"], text)
        if body_hash(new) == body_hash(path.read_text(encoding="utf-8", errors="replace")):
            report.append(f"{path.name}: unchanged")
            continue
        old_about = sources.about_of(folder, path.name) or ""
        mark = f" ({sources.AUTO_MARK})" if sources.AUTO_MARK in old_about else ""
        sources.write_text(folder, path, new, f"Web page{mark}: {title or head['title']} ({head['source_url']}), "
                                              f"fetched {time.strftime('%Y-%m-%d')}")
        report.append(f"{path.name}: updated")
    return report or ["No saved web pages in this collection."]


def list_pages(folder: Path) -> str:
    pages = saved_pages(folder)
    if not pages:
        return f"No web pages saved in {folder.name}."
    return "\n".join([f"Web pages in {folder.name}:"] +
                     [f"  {p.name}  {h['source_url']}  (fetched {h['fetched']})" for p, h in pages])


def main(args: list[str]) -> None:
    if len(args) < 2 or args[0] in ("-h", "--help"):
        print(__doc__)
        return
    import skill_actions
    import skills
    skills.terminal(skill_actions.web_import(" ".join(args), skills.Context(get_library=lambda: None)))


if __name__ == "__main__":
    main(sys.argv[1:])
