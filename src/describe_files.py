"""Draft a one-line "about" for each document, for the "files" section of data/collection.json.

Usage (from the project root, with Ollama running):
    python src/describe_files.py data            # only files with no "about" yet
    python src/describe_files.py data --all      # redo every file

What it does: reads the first pages of each document and asks the chat model for
one short sentence on what that document is about (who issued it, its subject, the
year if it names one). You review every line: y keeps it, e lets you type your own,
Enter skips the file (the default is No). Nothing else in the file changes, and the
old file is saved as collection.json.bak.

Why: query rewriting and the web search query use these lines, taken from the files
closest to the question, instead of one description for the whole folder. That keeps
a physics chapter from being searched as "a membership handbook".

The model can be wrong about a document. Read each line before you accept it.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from collection import validate  # noqa: E402
from loader import load_documents  # noqa: E402
from rag import ask, parse  # noqa: E402

FIRST_CHARS = 2500   # text from the start of each document sent to the model
ABOUT_CHARS = 200    # longest "about" line kept

PROMPT = """This is the start of a document called "{file}".

{text}

Write ONE short sentence (at most 25 words) saying what this document is: who issued it, its subject,
and the year or edition if the text names one. Use only facts in the text. Do not guess.
Reply with JSON only: {{"about": "<sentence>"}}"""


def first_text(docs, name: str) -> str:
    text = ""
    for d in docs:
        if d.metadata.get("source_file") == name:
            text += d.page_content.strip() + "\n"
            if len(text) >= FIRST_CHARS:
                break
    return text[:FIRST_CHARS]


def draft(name: str, text: str) -> str:
    about = parse(ask(PROMPT.format(file=name, text=text), stage="describe")).get("about", "")
    return " ".join(str(about).split())[:ABOUT_CHARS]


def review(name: str, about: str) -> str | None:
    print(f"\n{name}\n  draft: {about or '(the model gave nothing)'}")
    choice = input("  Keep it (y), edit (e), or skip (Enter): ").strip().lower()
    if choice in ("y", "yes") and about:
        return about
    if choice in ("e", "edit"):
        typed = input("  Your line: ").strip()
        return typed[:ABOUT_CHARS] or None
    return None


def main(data_dir: str, redo: bool) -> None:
    path = Path(data_dir) / "collection.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    validate(raw)  # stop early on a broken file
    sections = raw.get("files", {})

    docs, report = load_documents(data_dir)
    names = [r["file"] for r in report if not r["error"] and r["chars"] > 0]
    todo = [n for n in names if redo or not sections.get(n, {}).get("about")]
    if not todo:
        print("Every readable file already has an \"about\" line. Use --all to redo them.")
        return

    accepted = {}
    for name in todo:
        about = review(name, draft(name, first_text(docs, name)))
        if about:
            accepted[name] = about
    if not accepted:
        print("\nNothing accepted. The file is unchanged.")
        return

    files = {n: dict(s) for n, s in sections.items()}
    for name, about in accepted.items():
        files.setdefault(name, {})["about"] = about
    result = {**raw, "files": files}
    validate(result)
    print("\nNew \"files\" section:")
    print(json.dumps(files, indent=2, ensure_ascii=False))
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
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else str(ROOT / "data"), "--all" in sys.argv)
