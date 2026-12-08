"""Propose data/collection.json for any set of documents. You review it before it is saved.

Usage (from the project root, with Ollama running):
    python src/suggest_conditions.py data

What it does: reads a sample of each document, asks the chat model for groups of
mutually exclusive alternatives that change which answer applies (a season,
a plan type, a region...), then CHECKS every proposed word against the real text:
words that never appear are dropped, and so are groups left with fewer than two
values. Then YOU decide, group by group, after seeing example sentences and a warning
when a value lives in different documents from the others (probably another meaning
of the word). Nothing is added unless you say y, groups already in the file are kept,
and the old file is saved as collection.json.bak.

A model proposal is only a suggestion: it can miss a real group and it can suggest
words that are just topics (a school subject, "english"). Read the examples.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunker import chunk_documents  # noqa: E402
from collection import validate  # noqa: E402
from loader import load_documents  # noqa: E402
from picker import candidate_units  # noqa: E402
from rag import ask, parse  # noqa: E402

CHUNKS_PER_FILE = 8     # excerpts per document sent to the model (keeps the prompt small)
MIN_MENTIONS = 2        # a value must be mentioned at least this often across the documents

PROMPT = """These are excerpts from a document called "{file}".

{excerpts}

Find groups of mutually exclusive alternatives that change which answer applies, where the excerpts give a different fact or rule for each alternative. Examples: season (spring or fall), plan type (basic or premium), region (domestic or international), product version, customer type.
Rules: at most 3 groups. Each group has at least 2 values. Each value lists 1 to 3 words exactly as they appear in the excerpts, in lowercase. If there are no such groups, use an empty object.
Reply with JSON only: {{"description": "<one sentence on what this document is about>", "groups": {{"<group name, one lowercase word>": {{"<Value>": ["<word>"]}}}}}}"""


def spread(items: list, n: int) -> list:
    """n items spread evenly over the list."""
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def mentions(word: str, text: str) -> int:
    return len(re.findall(rf"\b{re.escape(word)}\b", text, re.I))


def mentions_in(words: list[str], units: list[tuple[str, str]]) -> list[tuple[str, str]]:
    pats = [re.compile(rf"\b{re.escape(w)}\b", re.I) for w in words]
    return [(f, t) for f, t in units if any(p.search(t) for p in pats)]


def short(text: str, n: int = 150) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def review_group(name: str, values: dict[str, list[str]], units: list[tuple[str, str]]) -> bool:
    """Show the evidence for one proposed group and ask. Default is No."""
    hits = {v: mentions_in(words, units) for v, words in values.items()}
    print(f"\nGroup '{name}': " + ", ".join(f"{v} ({'/'.join(w)})" for v, w in values.items()))
    for v, h in hits.items():
        per_file: dict[str, int] = {}
        for f, _ in h:
            per_file[f[:28]] = per_file.get(f[:28], 0) + 1
        print(f"  {v}: {len(h)} sentences  {per_file}")
        for f, t in sorted(h, key=lambda x: len(x[1]))[:2]:
            print(f"      e.g. \"{short(t)}\"")
    # A real condition group has its values in the SAME documents. A value found mostly in
    # documents where the others never appear is probably a different meaning of the word.
    warn = []
    for v, h in hits.items():
        for w, other in hits.items():
            if v == w or not h:
                continue
            files_w = {f for f, _ in other}
            share = sum(1 for f, _ in h if f in files_w) / len(h)
            if share < 0.5:
                warn.append(f"{share:.0%} of the sentences with '{v}' are in documents that never mention '{w}' "
                            "(probably a different meaning, or just a topic)")
    for v, words in values.items():  # a word that is also part of another value's name cannot tell them apart
        for w, _ in hits.items():
            if v != w:
                for word in words:
                    if re.search(rf"\b{re.escape(word)}\b", w, re.I):
                        warn.append(f"the word '{word}' (for '{v}') is also part of the name '{w}'")
    for line in dict.fromkeys(warn):
        print(f"  WARNING: {line}.")
    return input(f"Add group '{name}'? (y/N): ").strip().lower() in ("y", "yes")


def main(data_dir: str) -> None:
    docs, _ = load_documents(data_dir)
    chunks = chunk_documents(docs)
    if not chunks:
        sys.exit(f"No readable documents in {data_dir}")
    full_text = "\n".join(c.page_content for c in chunks)
    units = [(c.metadata["source_file"], u["text"]) for c in chunks for u in candidate_units(c.page_content)]
    files = list(dict.fromkeys(c.metadata["source_file"] for c in chunks))

    proposed: dict[str, dict[str, set[str]]] = {}
    descriptions = []
    for f in files:
        sample = spread([c for c in chunks if c.metadata["source_file"] == f], CHUNKS_PER_FILE)
        excerpts = "\n---\n".join(c.page_content.strip()[:700] for c in sample)
        print(f"Reading {f} ...", flush=True)
        reply = parse(ask(PROMPT.format(file=f, excerpts=excerpts)))
        if reply.get("description"):
            descriptions.append(str(reply["description"]).strip())
        for group, values in (reply.get("groups") or {}).items():
            if not isinstance(values, dict):
                continue
            g = re.sub(r"\W+", "_", str(group).strip().lower()).strip("_")
            if not g or g == "year":
                continue
            for value, words in values.items():
                if isinstance(words, str):
                    words = [words]
                if isinstance(words, list):
                    proposed.setdefault(g, {}).setdefault(str(value).strip().title(), set()).update(
                        w.strip().lower() for w in words if isinstance(w, str) and w.strip())

    # Check every word against the real text. Keep a value only if it is actually used.
    found: dict[str, dict[str, list[str]]] = {}
    for g, values in proposed.items():
        kept = {}
        for value, words in values.items():
            present = sorted(w for w in words if mentions(w, full_text) >= 1)
            if present and sum(mentions(w, full_text) for w in present) >= MIN_MENTIONS:
                kept[value] = present
        all_words = [w for words in kept.values() for w in words]
        if len(kept) >= 2 and len(all_words) == len(set(all_words)):  # words must not be shared
            found[g] = kept

    path = Path(data_dir) / "collection.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing = validate(raw)  # every group, including per-file ones, so none is proposed twice
    if existing["condition_groups"]:
        print(f"\nAlready in {path.name}: {', '.join(existing['condition_groups'])} (kept as they are)")

    description = " ".join(dict.fromkeys(descriptions))[:300]
    if len(descriptions) > 1:
        merged = parse(ask("Combine these descriptions into ONE short sentence on what the documents are about:\n"
                           + "\n".join(f"- {d}" for d in descriptions)
                           + '\nReply with JSON only: {"description": "<sentence>"}')).get("description")
        description = str(merged or description).strip()

    new = {g: v for g, v in found.items() if g not in existing["condition_groups"]}
    skipped = [g for g in found if g in existing["condition_groups"]]
    if skipped:
        print(f"Proposed but already defined, not shown again: {', '.join(skipped)}")
    accepted = {g: v for g, v in new.items() if review_group(g, v, units)}

    # Save the file's own shape: new groups go to the top level (all files);
    # per-file "files" sections and any other keys are kept exactly as they were.
    result = {**raw, "description": existing["description"] or description,
              "condition_groups": {**raw.get("condition_groups", {}), **accepted},
              "clarify": raw.get("clarify", {})}
    validate(result)  # raises on a bad shape before anything is written
    print("\nResult:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not accepted and path.exists() and result["description"] == existing["description"]:
        print("\nNothing new to add. The file is unchanged.")
        return
    if input(f"\nSave to {path}? (y/N): ").strip().lower() in ("y", "yes"):
        if path.exists():
            backup = path.with_suffix(".json.bak")
            backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"The old file is kept as {backup.name}.")
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Saved. Edit it any time; it is read at every start.")
    else:
        print("Not saved.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data"))
