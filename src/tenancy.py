"""Multi-user mode (phase 1 of the multi-user design): logins, a common library and private documents.

Off by default. RAG_MULTIUSER=1 turns it on for the chat server. Then:

    library/                         RAG_LIBRARY_DIR
      common/<collection>/...        every user can search these (only admins add to them)
      users/<user key>/...           one user's private documents; nobody else searches them

Who is asking comes from Open WebUI, which sends the signed-in user's id and email with each call
when it runs with ENABLE_FORWARD_USER_INFO_HEADERS=True (headers X-OpenWebUI-User-Id and
X-OpenWebUI-User-Email). Anyone can send such a header, so the server trusts it only on calls that
also carry the server's API key (RAG_API_KEY), which only Open WebUI has. Multi-user mode refuses to
start without that key, and refuses calls that name no user.

Isolation by construction: each user's private folder has its own store (a separate LanceDB folder),
and a user's library is built from the common collections plus that user's folder only. No search
filter decides who sees what, so there is no filter to get wrong.

Memory: the common collections are opened once and shared by every user. A user without private
documents gets the shared common library itself. A user with private documents gets their own
library (the common indexes plus theirs); at most RAG_MAX_OPEN_USERS of those stay open (least
recently used are closed). Known limit (phase 1): a question that no collection clearly wins is
searched in all of that user's collections together, which builds an in-memory copy of them
(library.Library.all_index). Fine for tens of users; phase 3 replaces it with a search that reads
several indexes without copying them.
"""
import hashlib
import json
import os
import re
import time
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MULTIUSER = os.environ.get("RAG_MULTIUSER", "0") == "1"
LIBRARY_DIR = Path(os.environ.get("RAG_LIBRARY_DIR") or ROOT / "library")
ADMINS = {e.strip().lower() for e in os.environ.get("RAG_ADMINS", "").split(",") if e.strip()}
MAX_OPEN_USERS = int(os.environ.get("RAG_MAX_OPEN_USERS", "20"))
# Signed identity (phase 2d): with RAG_USER_JWT_SECRET set (start.sh shares it with Open WebUI as
# FORWARD_USER_INFO_HEADER_JWT_SECRET), the user comes only from a token Open WebUI signs (HS256) and
# plain user headers are refused, so even a leaked API key cannot be used to pose as another user.
JWT_SECRET = os.environ.get("RAG_USER_JWT_SECRET", "")
USER_JWT_HEADER = "x-openwebui-user-jwt"
USER_ID_HEADER = "x-openwebui-user-id"
USER_EMAIL_HEADER = "x-openwebui-user-email"
PRIVATE = "my-documents"                       # the name of a user's own collection
PRIVATE_NAMES = {PRIVATE, "private", "mine", "my", "me"}
COMMON_NAMES = {"common", "shared", "public"}
# Skills a user may run in multi-user mode. The others (study guide, research, web import, skill
# management) write to folders shared by everyone and come in a later phase.
ALLOWED_COMMANDS = {"library", "ask-documents", "help", "commands", "study-guide", "research"}
STUDY_DIR = ROOT / "study"
RESEARCH_DIR = ROOT / "research"


@dataclass(frozen=True)
class User:
    id: str
    email: str = ""
    role: str = ""   # "admin" in a signed Open WebUI token makes the user an admin here too

    @property
    def key(self) -> str:
        """A folder-safe name for this user: never the raw id, which could contain '../'."""
        return hashlib.sha256(self.id.encode("utf-8")).hexdigest()[:16]

    @property
    def is_admin(self) -> bool:
        return self.role == "admin" or (bool(self.email) and self.email.lower() in ADMINS)


def _b64url(part: str) -> bytes:
    import base64
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def verify_jwt(token: str, secret: str, now: float | None = None) -> dict | None:
    """The claims of an HS256 token signed with secret and not expired, else None. Standard library
    only (the format: base64url(header).base64url(claims).base64url(HMAC-SHA256 of the first two))."""
    import hmac
    import json
    import time
    try:
        head, body, sig = token.split(".")
        if json.loads(_b64url(head)).get("alg") != "HS256":
            return None
        want = hmac.new(secret.encode(), f"{head}.{body}".encode(), "sha256").digest()
        if not hmac.compare_digest(want, _b64url(sig)):
            return None
        claims = json.loads(_b64url(body))
    except (ValueError, TypeError, AttributeError):
        return None
    if not isinstance(claims, dict) or float(claims.get("exp", 0)) < (now or time.time()):
        return None
    return claims


def user_from_headers(headers: dict[str, str]) -> User | None:
    """The user named by Open WebUI's headers (lower-case names), or None. With JWT_SECRET set, only
    a valid signed token counts."""
    if JWT_SECRET:
        claims = verify_jwt(headers.get(USER_JWT_HEADER) or "", JWT_SECRET)
        if not claims or not str(claims.get("sub") or "").strip():
            return None
        return User(str(claims["sub"])[:200], str(claims.get("email") or "")[:320], str(claims.get("role") or ""))
    uid = (headers.get(USER_ID_HEADER) or "").strip()
    if not uid or len(uid) > 200:
        return None
    email = (headers.get(USER_EMAIL_HEADER) or "").strip()
    return User(uid, email if len(email) <= 320 else "")


def common_dir(root: Path | None = None) -> Path:
    return Path(root or LIBRARY_DIR) / "common"


def user_dir(user: User, root: Path | None = None, create: bool = False) -> Path:
    d = Path(root or LIBRARY_DIR) / "users" / user.key
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _has_documents(folder: Path) -> bool:
    from loader import SUPPORTED
    return folder.is_dir() and any(
        p.is_file() and p.suffix.lower() in SUPPORTED and not any(
            x.startswith(".") or x == "removed" for x in p.relative_to(folder).parts)
        for p in folder.rglob("*"))


class Libraries:
    """The open libraries of every user. Thread-safe; cheap to call before each question (it checks
    file names, sizes and times, and re-reads only what changed)."""

    def __init__(self, root: Path | None = None, open_collection=None):
        self.root = Path(root or LIBRARY_DIR)
        self._open = open_collection or open_locked
        self._lock = threading.RLock()
        self._common_key = None
        self._common: dict = {}            # {collection name: rag.Index}, shared by all users
        self._common_lib = None            # library.Library over the common collections only
        self._users: OrderedDict = OrderedDict()   # user key -> (private version, Library, common indexes)
        self._user_locks: dict[str, threading.Lock] = {}
        self._reloading = None             # the common documents' key being read in the background
        self.background_reload = os.environ.get("RAG_COMMON_RELOAD", "background") == "background"

    # ---------- common ----------

    def common_pending(self) -> list[str] | None:
        """While changed common documents are being read in the background: what changed, else None.
        Saved answers are not used meanwhile (src/server.py), and replies say so."""
        from library import documents_key
        folder = common_dir(self.root)
        key = documents_key(str(folder)) if folder.is_dir() else ()
        with self._lock:
            if self._common_lib is None or key == self._common_key:
                return None
            self._load_common()   # starts the background read if it is not running
            changed = sorted({n for n, *_ in set(key) ^ set(self._common_key or ())})
            return changed or ["common documents"]

    def _load_common(self):
        from library import Library, collection_folders, documents_key, store_name
        folder = common_dir(self.root)
        key = documents_key(str(folder)) if folder.is_dir() else ()
        if key == self._common_key and self._common_lib is not None:
            return
        if self._common_lib is not None and self.background_reload:
            # Changed common documents are read in the background; everyone keeps the version read
            # before until the new one is ready (no one waits on the shared lock meanwhile).
            if self._reloading != key:
                self._reloading = key
                threading.Thread(target=self._reload_common, args=(key,), daemon=True, name="common-reload").start()
            return
        self._common, self._common_key, self._common_lib = self._read_common(folder, key)
        self._users.clear()   # every user library holds the old common indexes (also checked in for_user)

    def _reload_common(self, key) -> None:
        try:
            common, _, lib = self._read_common(common_dir(self.root), key)
        except Exception as err:   # noqa: BLE001  (a broken file: keep the old version, try at the next change)
            print(f"[users] re-reading the common documents failed: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
            with self._lock:
                self._reloading = None
            return
        with self._lock:
            self._common, self._common_key, self._common_lib = common, key, lib
            self._users.clear()
            self._reloading = None
        print("[users] common documents re-read", file=sys.stderr, flush=True)

    def _read_common(self, folder, key):
        from library import Library, collection_folders, store_name
        indexes = {}
        if _has_documents(folder):
            for name, sub in collection_folders(str(folder)).items():
                if name in PRIVATE_NAMES:
                    print(f"[users] common collection {name!r} is a reserved name; rename the folder",
                          file=sys.stderr, flush=True)
                    continue
                print(f"[users] common collection {name}: {sub}", file=sys.stderr, flush=True)
                indexes[name] = self._open(str(sub), store_name=store_name(sub))
        return indexes, key, Library(dict(indexes))

    def common_names(self) -> list[str]:
        with self._lock:
            self._load_common()
            return list(self._common)

    def common_version(self) -> str:
        """Changes whenever a common document, the reader or the models change (for cache keys)."""
        from config import CHAT_MODEL, EMBED_MODEL, GRADE_MODEL
        with self._lock:
            self._load_common()
            return hashlib.sha1(repr((self._common_key, CHAT_MODEL, EMBED_MODEL, GRADE_MODEL)).encode()).hexdigest()[:16]

    # ---------- per user ----------

    def private_version(self, user: User) -> str | None:
        """None when the user has no private documents, else a short hash of their files."""
        from library import documents_key
        folder = user_dir(user, self.root)
        if not _has_documents(folder):
            return None
        return hashlib.sha1(repr(documents_key(str(folder))).encode()).hexdigest()[:16]

    def forget(self, key: str) -> None:
        """Drop a deleted user's open library (see forget_user)."""
        with self._lock:
            self._users.pop(key, None)
            self._user_locks.pop(key, None)

    def for_user(self, user: User):
        """The library this user searches: the common collections, plus "my-documents" if they have any.
        Reading a user's new files holds only that user's lock, so other users are not kept waiting."""
        from library import Library, store_name
        with self._lock:
            self._load_common()
            common, common_lib = self._common, self._common_lib
            ulock = self._user_locks.setdefault(user.key, threading.Lock())
        _note_owner(user, self.root)
        with ulock:
            private = self.private_version(user)
            if private is None:
                with self._lock:
                    self._users.pop(user.key, None)
                return common_lib
            with self._lock:
                cached = self._users.get(user.key)
                if cached and cached[0] == private and cached[2] is common:
                    self._users.move_to_end(user.key)
                    return cached[1]
            folder = user_dir(user, self.root)
            indexes = dict(common)
            indexes[PRIVATE] = self._open(str(folder), store_name=store_name(folder))   # slow part, no shared lock
            lib = Library(indexes)
            with self._lock:
                self._users[user.key] = (private, lib, common)
                while len(self._users) > MAX_OPEN_USERS:
                    self._users.popitem(last=False)
            return lib

    def open_users(self) -> int:
        return len(self._users)


def _note_owner(user: User, root: Path | None = None) -> None:
    """Make the user's folder and note whose it is (.owner holds the sign-in email), so an admin
    can add files for them: python src/tenancy.py add <email> <file>."""
    d = user_dir(user, root, create=True)
    owner = d / ".owner"
    if user.email and not owner.exists():
        owner.write_text(user.email + "\n", encoding="utf-8")


def folder_of_email(email: str, root: Path | None = None) -> Path | None:
    users = Path(root or LIBRARY_DIR) / "users"
    for owner in sorted(users.glob("*/.owner")) if users.is_dir() else []:
        if owner.read_text(encoding="utf-8").strip().lower() == email.strip().lower():
            return owner.parent
    return None


def open_locked(folder: str, store_name: str | None = None):
    """rag.open_collection, with one writer per store across processes (src/locks.py)."""
    import locks
    import rag
    with locks.index_lock(store_name or Path(folder).name):
        return rag.open_collection(folder, store_name=store_name)


# ---------- a deleted user (Open WebUI's user.deleted event) ----------

KEY_RE = re.compile(r"^[0-9a-f]{16}$")


def forget_user(key: str, root: Path | None = None) -> list[str]:
    """Delete everything kept for one user: their documents, the index made from them, their study
    guides and research runs, cached answers and indexing status. Permanent. Waits for an indexing job
    on their folder to finish first. Returns what was deleted (for the log)."""
    import shutil
    import cache
    import locks
    from config import STORE_DIR
    from library import store_name
    if not KEY_RE.match(key or ""):
        raise ValueError("not a user key")
    folder = Path(root or LIBRARY_DIR) / "users" / key
    name = store_name(folder)
    gone = []
    with locks.index_lock(name):
        import formats
        import summary
        for d in [folder, *Path(STORE_DIR).glob(f"*/*/collections/{name}"),
                  STUDY_DIR / "users" / key, RESEARCH_DIR / "users" / key,
                  summary.folder_dir(folder), formats.converted_dir(folder)]:
            if d.exists():
                shutil.rmtree(d)
                gone.append(str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d))
    cache.client().delete(INDEXING_KEY + key)
    n = cache.forget_user(key)
    if n:
        gone.append(f"{n} cached answer(s)")
    return gone


def user_keys(root: Path | None = None) -> list[str]:
    """Keys of every user folder."""
    users = Path(root or LIBRARY_DIR) / "users"
    return sorted(d.name for d in users.iterdir() if d.is_dir() and KEY_RE.match(d.name)) if users.is_dir() else []


# ---------- indexing in the background (phase 2d) ----------

INDEX_QUEUE = "ldl:index-jobs"


INDEXING_KEY = "ldl:indexing:"   # + folder name: {"files", "since", "step"} while a folder is being read
INDEXING_TTL = 120                 # renewed every few seconds while reading: a crashed job is soon forgotten
QUEUED_TTL = 1800                  # a job waiting for the indexing worker
_jobs_here = 0                     # folders being read in this process (for the progress figure)
_jobs_lock = threading.Lock()


def _set_status(folder: Path, files: list[str] | None = None, step: str | None = None,
                ttl: int = INDEXING_TTL) -> None:
    import cache
    key = INDEXING_KEY + Path(folder).name
    try:
        old = json.loads(cache.client().get(key) or "{}")
    except (TypeError, ValueError):
        old = {}
    st = {"files": sorted(set(old.get("files", [])) | set(files or [])), "since": old.get("since") or time.time(),
          "step": step if step is not None else old.get("step", "")}
    cache.client().set(key, json.dumps(st), ex=ttl)


def indexing_status(folder: Path) -> dict | None:
    """{"files", "since", "step"} while this folder's new files are being read, else None
    (shared through Valkey, so every server sees what the indexing worker is doing)."""
    import cache
    raw = cache.client().get(INDEXING_KEY + Path(folder).name)
    try:
        return json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None


def index_now(folder: Path) -> None:
    """Read new or changed files of this folder into its store, so the next question finds them ready.
    While it runs, indexing_status(folder) says so, with the current step every few seconds."""
    global _jobs_here
    import cache
    import progress
    from library import store_name
    done = threading.Event()

    def report():   # progress.CURRENT is per process: shown only while this is the one job here
        while not done.wait(5):
            cur = progress.CURRENT
            with _jobs_lock:
                alone = _jobs_here == 1
            step = (f"{cur['what'].lower()}: {cur['done'] * 100 // max(cur['total'], 1)}% done"
                    if cur and alone else "")
            _set_status(folder, step=step)

    with _jobs_lock:
        _jobs_here += 1
    _set_status(folder)
    reporter = threading.Thread(target=report, daemon=True, name="index-status")
    reporter.start()
    try:
        open_locked(str(folder), store_name=store_name(folder))
    finally:
        done.set()
        reporter.join()   # its last write must not land after the delete below
        with _jobs_lock:
            _jobs_here -= 1
        cache.client().delete(INDEXING_KEY + Path(folder).name)


def request_index(folder: Path, files: list[str] | None = None) -> str:
    """Index a folder soon, without making the caller wait: a job for the indexing worker
    (src/indexer.py) when Valkey is in use, else a thread in this process. Returns which.
    files: the names being added, for the "still being read" note (indexing_status)."""
    import cache
    _set_status(folder, files, ttl=QUEUED_TTL)
    if cache.kind() == "valkey":
        cache.client().rpush(INDEX_QUEUE, str(Path(folder).resolve()))
        return "queued"
    threading.Thread(target=_index_quietly, args=(Path(folder),), daemon=True, name="index").start()
    return "thread"


def _index_quietly(folder: Path) -> None:
    try:
        index_now(folder)
    except Exception as err:
        print(f"[users] indexing {folder.name} failed: {type(err).__name__}: {err}", file=sys.stderr, flush=True)


# ---------- which folder a /library command may change ----------

_SAFE = re.compile(r"^[\w.-]+$")


def folder_for(user: User, name: str, root: Path | None = None) -> Path | None:
    """The folder a /library command names, for this user. PermissionError when the user may not
    change it; None when the name is not a collection (the caller then treats it as the item)."""
    n = name.strip().lower()
    if n in PRIVATE_NAMES:
        return user_dir(user, root, create=True)
    common = common_dir(root)
    if n in COMMON_NAMES or (_SAFE.match(name) and (common / name).is_dir() and not name.startswith(".")):
        if not user.is_admin:
            raise PermissionError("only an admin can add to or change the common library. "
                                  "Your own documents: /library add <web address> (saved privately).")
        if n in COMMON_NAMES:   # "common" alone: the general collection (files directly in common/ are not read)
            (common / "general").mkdir(parents=True, exist_ok=True)
            return common / "general"
        return common / name
    return None


def read_folder(user: User, name: str, root: Path | None = None) -> Path | None:
    """The folder of a collection this user may READ (study guides): their own, or a common one."""
    n = name.strip().lower()
    if n in PRIVATE_NAMES:
        return user_dir(user, root, create=True)
    common = common_dir(root)
    if _SAFE.match(name) and not name.startswith(".") and (common / name).is_dir():
        return common / name
    return None


def study_dir(user: User, folder: Path, root: Path | None = None) -> Path:
    """Where a study guide of this folder is kept: one shared guide per common collection (built once,
    read by everyone), and each user's own guide of their own documents."""
    common = common_dir(root)
    if folder.parent == common:
        return STUDY_DIR / "common" / folder.name
    return STUDY_DIR / "users" / user.key


def may_build(user: User, folder: Path, root: Path | None = None) -> str | None:
    """Why this user may not build a study guide of this folder, or None."""
    if folder.parent == common_dir(root) and not user.is_admin:
        return ("there is no study guide for this common collection yet, and only an admin can build one "
                "(it is built once and shared with everyone). /study-guide my-documents builds one of your own.")
    return None


def check_item(user: User, item: str) -> str | None:
    """Why a /library item is refused for this user, or None. Users add web addresses only: a file
    path would copy a file from the server's disk (another user's documents, say) into their library."""
    if user.is_admin:
        return None
    if item.startswith(("http://", "https://")):
        return None
    return "only web addresses (http:// or https://) can be added here; ask an admin to add files."


def main(args: list[str]) -> None:
    """python src/tenancy.py users                 people who have used multi-user mode, with their folders
       python src/tenancy.py add <email> <file>..  copy files into that person's own documents"""
    users = LIBRARY_DIR / "users"
    if args[:1] == ["users"]:
        for owner in sorted(users.glob("*/.owner")) if users.is_dir() else []:
            print(f"{owner.read_text(encoding='utf-8').strip()}  {owner.parent}")
        return
    if len(args) >= 3 and args[0] == "add":
        folder = folder_of_email(args[1])
        if folder is None:
            raise SystemExit(f"No folder for {args[1]} yet: they need to ask one question first.")
        sys.path.insert(0, str(ROOT / "src"))
        import sources
        print("\n".join(sources.add_files(folder, args[2:])))
        return
    print(main.__doc__)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main(sys.argv[1:])
