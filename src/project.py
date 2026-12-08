"""Projects: a named set of documents that sets the scope of questions and study guides.

A project is a collection folder (#6) with a display name and settings in its collection.json,
so routing, search, citations and traces work on it unchanged. Projects live in the library
folder: RAG_DATA_DIR, else <project>/collections.

    python src/project.py list
    python src/project.py create "Physics exam"
    python src/project.py add "Physics exam" ~/Books/physics.pdf ~/Books/notes.pdf
    python src/project.py add "Physics exam" https://example.edu/notes/zener.html
    python src/project.py files "Physics exam"
    python src/project.py sources "Physics exam"          files and web pages, with the last change
    python src/project.py remove "Physics exam" notes.pdf
    python src/project.py undo "Physics exam"             reverse the last add or remove
    python src/project.py settings "Physics exam"
    python src/project.py settings "Physics exam" study.scope=file:physics.pdf study.progress=on

Settings (in collection.json, under "study"):
  scope      "project" (default): a study guide covers every document in the project;
             "file:<name>": only that document.
  progress   null until the user is asked; "on" or "off" (used by the study tutor, phase B).

remove never deletes: the file is moved to <project root>/removed/<project>/, outside the
library, so it is no longer searched. Delete it there yourself if you want it gone.
Existing collections (physics, investing...) are projects too; their name is the folder name
until one is set.
"""
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from loader import SUPPORTED  # noqa: E402

DEFAULT_STUDY = {"scope": "project", "progress": None}


def library_root() -> Path:
    return Path(os.environ.get("RAG_DATA_DIR") or ROOT / "collections")


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "project"


def _settings_path(folder: Path) -> Path:
    return folder / "collection.json"


def read_settings(folder: Path) -> dict:
    p = _settings_path(folder)
    raw = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    raw.setdefault("name", folder.name)
    raw["study"] = {**DEFAULT_STUDY, **(raw.get("study") or {})}
    return raw


def write_settings(folder: Path, settings: dict) -> None:
    p = _settings_path(folder)
    if p.exists():   # keep the previous version (.bak is never read as a document)
        shutil.copy2(p, folder / "collection.before-last-change.json.bak")
    p.write_text(json.dumps(settings, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def projects(root: Path | None = None) -> dict[str, Path]:
    """{display name: folder} for every project folder in the library."""
    root = root or library_root()
    if not root.is_dir():
        return {}
    out = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        out[read_settings(d)["name"]] = d
    return out


def find(name: str, root: Path | None = None) -> Path:
    """The folder of a project, by display name or folder name (case does not matter)."""
    want = name.strip().lower()
    for display, folder in projects(root).items():
        if want in (display.lower(), folder.name.lower(), slug(display)):
            return folder
    raise SystemExit(f"No project named {name!r}. `python src/project.py list` shows them.")


def files(folder: Path) -> list[Path]:
    return [p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED]


def create(name: str, description: str = "", root: Path | None = None) -> Path:
    root = root or library_root()
    if name.strip().lower() in {n.lower() for n in projects(root)}:
        raise SystemExit(f"A project named {name!r} already exists.")
    folder = root / slug(name)
    n = 2
    while folder.exists():
        folder = root / f"{slug(name)}-{n}"
        n += 1
    folder.mkdir(parents=True)
    write_settings(folder, {"name": name, "description": description, "study": dict(DEFAULT_STUDY)})
    return folder


def add(folder: Path, paths: list[str], replace: bool = False) -> list[str]:
    """Copy documents into the project. Returns one line per file saying what happened."""
    report = []
    for p in map(Path, paths):
        p = p.expanduser()
        if not p.is_file():
            report.append(f"skipped {p}: not a file")
        elif p.suffix.lower() not in SUPPORTED:
            report.append(f"skipped {p.name}: only {', '.join(sorted(SUPPORTED))} can be read")
        elif (folder / p.name).exists() and not replace:
            report.append(f"skipped {p.name}: already in the project (use --replace to update it)")
        else:
            shutil.copy2(p, folder / p.name)
            report.append(f"added {p.name}")
    return report


def remove(folder: Path, filename: str, root: Path | None = None) -> Path:
    target = folder / filename
    if not target.is_file():
        raise SystemExit(f"{filename!r} is not in this project. `files` lists them.")
    removed = (root or library_root()).parent / "removed" / folder.name
    removed.mkdir(parents=True, exist_ok=True)
    dest = removed / f"{time.strftime('%Y%m%d-%H%M%S')}-{filename}"
    shutil.move(str(target), dest)
    return dest


def set_setting(folder: Path, assignment: str) -> str:
    """study.scope=project | study.scope=file:<name> | study.progress=on|off | description=..."""
    key, _, value = assignment.partition("=")
    key, value = key.strip(), value.strip()
    s = read_settings(folder)
    if key == "study.scope":
        if value != "project" and not value.startswith("file:"):
            raise SystemExit("study.scope must be 'project' or 'file:<file name>'")
        if value.startswith("file:") and not (folder / value[5:]).is_file():
            raise SystemExit(f"{value[5:]!r} is not in this project")
        s["study"]["scope"] = value
    elif key == "study.progress":
        if value not in ("on", "off"):
            raise SystemExit("study.progress must be 'on' or 'off'")
        s["study"]["progress"] = value
    elif key in ("description", "name"):
        s[key] = value
    else:
        raise SystemExit(f"Unknown setting {key!r}: use study.scope, study.progress, description or name")
    write_settings(folder, s)
    return f"{key} = {value}"


def main(args: list[str]) -> None:
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = args[0], args[1:]
    if cmd == "list":
        found = projects()
        if not found:
            print(f"No projects yet in {library_root()}.")
        for name, folder in found.items():
            st = read_settings(folder)["study"]
            print(f"{name:30} {len(files(folder)):>3} document(s)   folder {folder.name}   "
                  f"study scope {st['scope']}, progress {st['progress'] or 'not asked yet'}")
    elif cmd == "create":
        folder = create(rest[0], " ".join(rest[1:]))
        print(f"Created project {rest[0]!r} in {folder}. Add documents with:  python src/project.py add \"{rest[0]}\" <files>")
    elif cmd == "add":   # files and web addresses; recorded, so `undo` reverses it (src/sources.py)
        import sources
        folder = find(rest[0])
        replace = "--replace" in rest
        for item in [a for a in rest[1:] if a != "--replace"]:
            try:
                print(sources.add(folder, item, replace))
            except sources.SourceError as err:
                print(f"skipped {item}: {err}")
        print("New documents are read and indexed at the next question or study build. "
              f"`python src/project.py undo \"{rest[0]}\"` reverses this.")
    elif cmd in ("sources", "list-sources"):
        import sources
        print(sources.list_sources(find(rest[0])))
    elif cmd == "undo":
        import sources
        print(sources.undo(find(rest[0])))
    elif cmd == "files":
        for f in files(find(rest[0])):
            print(f.name)
    elif cmd == "remove":
        import sources
        try:
            print(sources.remove(find(rest[0]), rest[1]))
        except sources.SourceError as err:
            raise SystemExit(str(err))
    elif cmd == "settings":
        folder = find(rest[0])
        for a in rest[1:]:
            print("set " + set_setting(folder, a))
        print(json.dumps(read_settings(folder), indent=1, ensure_ascii=False))
    else:
        raise SystemExit(f"Unknown command {cmd!r}.\n{__doc__}")


if __name__ == "__main__":
    main(sys.argv[1:])
