"""Draft test questions for ANY set of documents, so each collection gets its own score.

Usage (from the project root, with Ollama running):
    python tests/draft_questions.py data                 # 10 per file -> tests/drafted_questions.json
    python tests/draft_questions.py data 15 tests/my_questions.json

How it works: it picks sentences spread through each document, asks the chat model for a
question that the sentence answers plus the 1 to 4 words that carry the answer, and keeps
a draft only if those words really appear in the sentence. The output has the same format
as questions.json, with the source sentence added so you can review each one.

REVIEW THE FILE before trusting a score: delete questions that are vague or wrong.
Limits to keep in mind:
  - Drafted questions share words with their sentence, so they are EASIER than real user
    questions. A score on them is optimistic. Add questions in real users' words.
  - They are all answerable. Add a few by hand whose answer is NOT in the documents
    ("expected_keyword": null) to test that the system declines.
Then:  python tests/test_generation.py data 0 tests/drafted_questions.json
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from chunker import chunk_documents  # noqa: E402
from loader import load_documents  # noqa: E402
from picker import candidate_units, structural_issue  # noqa: E402
from rag import ask, norm, parse  # noqa: E402

PROMPT = """Sentence from a document:
"{sentence}"

Write one question that a reader might ask and that this sentence answers.
The question must make sense on its own: do not mention "the document", "the text", "the sentence" or "the passage", and do not repeat the answer in the question.
Also give "keyword": the 1 to 4 words from the sentence that carry the answer (a number, name, date or short phrase), copied exactly.
Reply with JSON only: {{"question": "<question>", "keyword": "<words>"}}"""

META = re.compile(r"\b(document|text|sentence|passage|excerpt|above|following)\b", re.I)


def pick_sentence(chunk_text: str) -> str | None:
    """A complete, answer-like sentence from the chunk: prefer one with a digit."""
    good = []
    for cand in candidate_units(chunk_text):
        t = cand["text"].strip()
        if 50 <= len(t) <= 300 and len(t.split()) >= 7 and not structural_issue(t):
            good.append(t)
    return next((t for t in good if re.search(r"\d", t)), good[0] if good else None)


def main(data_dir: str, per_file: int, out: Path) -> None:
    docs, _ = load_documents(data_dir)
    chunks = chunk_documents(docs)
    files = list(dict.fromkeys(c.metadata["source_file"] for c in chunks))
    drafts, seen = [], set()
    for f in files:
        mine = [c for c in chunks if c.metadata["source_file"] == f]
        # Even spread through the file first, then every other chunk as a fallback.
        step = max(1, len(mine) // per_file)
        first = list(range(0, len(mine), step))
        order = [mine[i] for i in first] + [c for i, c in enumerate(mine) if i not in set(first)]
        got = 0
        for c in order:
            if got >= per_file:
                break
            sentence = pick_sentence(c.page_content)
            if not sentence or sentence in seen:
                continue
            seen.add(sentence)
            reply = parse(ask(PROMPT.format(sentence=sentence)))
            q, kw = str(reply.get("question", "")).strip(), str(reply.get("keyword", "")).strip()
            if not (q.endswith("?") and len(q) >= 15 and 3 <= len(kw) and 1 <= len(kw.split()) <= 8):
                continue
            if norm(kw) not in norm(sentence) or norm(kw) in norm(q) or META.search(q):
                continue
            page = c.metadata.get("page")
            drafts.append({"question": q, "expected_source": [f], "expected_keyword": [kw],
                           "drafted_from": {"page": page + 1 if isinstance(page, int) else page, "sentence": sentence}})
            got += 1
        print(f"{f}: {got} questions drafted", flush=True)
    out.write_text(json.dumps(drafts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {len(drafts)} questions to {out}. Review and edit them before using the score.")


if __name__ == "__main__":
    a = sys.argv
    main(a[1] if len(a) > 1 else str(ROOT / "data"),
         int(a[2]) if len(a) > 2 else 10,
         Path(a[3]) if len(a) > 3 else ROOT / "tests" / "drafted_questions.json")
