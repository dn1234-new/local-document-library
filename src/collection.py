"""Per-collection settings, read from an optional data/collection.json.

Nothing in the code is specific to one set of documents. What does vary between
collections lives here:

  description       one sentence on what the documents are about (helps query rewriting)
  condition_groups  groups of mutually exclusive alternatives that change which answer
                    applies, e.g. {"plan": {"Basic": ["basic"], "Premium": ["premium"]}}
                    A passage that names only a different value than the question is rejected,
                    and a question that leaves the group open gets a clarifying question.
  clarify           optional fixed wording of that question per group

  files             optional per-file sections, keyed by file name:
                      {"Guide.pdf": {"about": "Membership handbook, 2027 edition",
                                     "condition_groups": {...}, "clarify": {...}}}
                    "about" gives context for query rewriting and web search queries.
                    A file's condition groups apply only to passages from that file.
                    Top-level condition groups apply to every file (the older shape).

No file means no condition groups: the system still answers, it just never asks
"which one?". `python src/suggest_conditions.py data` proposes groups and
`python src/describe_files.py data` drafts the "about" lines, both for you to review.
"""
import json
from pathlib import Path

EMPTY = {"description": "", "condition_groups": {}, "clarify": {}, "files": {}, "group_files": {}}


def _check_groups(groups, where: str) -> dict:
    if not isinstance(groups, dict):
        raise ValueError(f"{where}: condition_groups must be an object")
    for name, values in groups.items():
        if name == "year":
            raise ValueError(f"{where}: 'year' is built in, choose another group name")
        if not isinstance(values, dict) or len(values) < 2:
            raise ValueError(f"{where}: group '{name}' needs at least two values")
        for value, words in values.items():
            if not (isinstance(words, list) and words and all(isinstance(w, str) and w.strip() for w in words)):
                raise ValueError(f"{where}: '{name}' / '{value}' must be a non-empty list of words")
    return groups


def _check_clarify(clarify, where: str) -> dict:
    if not isinstance(clarify, dict) or not all(isinstance(v, str) for v in clarify.values()):
        raise ValueError(f"{where}: clarify must map group names to question text")
    return clarify


def validate(raw: dict, where: str = "collection.json") -> dict:
    """Returns {description, condition_groups, clarify, files, group_files}.
    condition_groups holds every group (top-level and per-file); group_files maps a group to the
    set of files it applies to, or None when it applies to all files (a top-level group)."""
    groups = dict(_check_groups(raw.get("condition_groups", {}), where))
    clarify = dict(_check_clarify(raw.get("clarify", {}), where))
    group_files: dict = {g: None for g in groups}
    files_raw = raw.get("files", {})
    if not isinstance(files_raw, dict):
        raise ValueError(f"{where}: files must map file names to sections")
    files = {}
    for name, sec in files_raw.items():
        w = f"{where}: files / {name}"
        if not isinstance(sec, dict):
            raise ValueError(f"{w} must be an object")
        fg = _check_groups(sec.get("condition_groups", {}), w)
        for g, values in fg.items():
            if g in groups and groups[g] != values:
                raise ValueError(f"{w}: group '{g}' is defined differently elsewhere; use the same values or another name")
            groups[g] = values
            if g in group_files and group_files[g] is None:
                continue  # a top-level group already applies to every file
            group_files.setdefault(g, set()).add(name)
        for g, q in _check_clarify(sec.get("clarify", {}), w).items():
            clarify.setdefault(g, q)
        files[name] = {"about": str(sec.get("about", "")).strip()}
    return {"description": str(raw.get("description", "")).strip(), "condition_groups": groups,
            "clarify": clarify, "files": files, "group_files": group_files}


def load_collection(data_dir: str) -> dict:
    path = Path(data_dir) / "collection.json"
    if not path.exists():
        return dict(EMPTY)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    return validate(raw, str(path))
