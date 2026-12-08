"""Shared scoring helpers for the test scripts (test_generation, review, compare_runs).

Three ways to judge an answer, kept separate on purpose:
  1. keyword   the expected words appear in the answer (cheap, strict, sometimes unfair)
  2. source    the answer came from the expected file
  3. judge     the chat model says whether the answer addresses the question. It never
               decides a score. It only FLAGS answers for a human to look at, because a
               model grading answers picked by the same model tends to approve them.
A human ruling (tests/review.py) is stored in the question file as accepted_answers /
wrong_answers and overrides the keyword check for that exact answer.
"""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_LOG = ROOT / "tests" / "run_log.json"


_DASHES = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2011": "-", "\u2212": "-",
                         "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def norm(text: str) -> str:
    """For keyword matching only: case, spacing, dash and quote styles, and the dot after an
    abbreviation ("Oct. 22" = "Oct 22") do not count. Decimals like "2.50" are kept."""
    text = text.translate(_DASHES).lower()
    text = re.sub(r"(?<=[a-z])\.(?=\s)", "", text)
    text = re.sub(r"\s*-\s*", " - ", text)
    return re.sub(r"\s+", " ", text).strip()


JUDGE_PROMPT = """Question: {question}

Answer (one sentence copied from a document):
{answer}

Does the answer directly address the question?
yes = it states what was asked. partly = related, but incomplete or only part of what was asked. no = it does not answer the question.
Reply with JSON only: {{"verdict": "yes" | "partly" | "no"}}"""


def judge(question: str, answer: str, ask, parse) -> str:
    """'yes' | 'partly' | 'no' | 'unknown'. `ask` and `parse` come from rag.py."""
    try:
        verdict = str(parse(ask(JUDGE_PROMPT.format(question=question, answer=answer), stage="judge")).get("verdict", "")).lower()
    except Exception:
        return "unknown"
    return verdict if verdict in ("yes", "partly", "no") else "unknown"


def ruling_for(question: dict, answer: str) -> str | None:
    """'accepted' or 'rejected' if a human already ruled on this exact answer."""
    a = norm(answer)
    if a in [norm(x) for x in question.get("accepted_answers", [])]:
        return "accepted"
    if a in [norm(x) for x in question.get("wrong_answers", [])]:
        return "rejected"
    return None


def flag_reason(row: dict) -> str | None:
    """Why a human should look at this answer, or None."""
    if not row.get("answerable") or row.get("status") != "answered" or row.get("ruling"):
        return None
    kw, verdict = row.get("keyword_in_answer"), row.get("judge")
    if kw is False and verdict in ("yes", "partly"):
        return f"keyword check says wrong, model says '{verdict}'"
    if kw is True and verdict == "no":
        return "keyword check says right, model says 'no'"
    if kw is True and row.get("source_ok") is False:
        return "keyword matches, but the answer came from a different file than expected"
    return None


def outcome(row: dict) -> str:
    """right | wrong | declined (answerable question) or declined_ok | answered_anyway (no answer in docs)."""
    if row.get("answerable") is False:
        return "answered_anyway" if row["status"] == "answered" else "declined_ok"
    if row["status"] != "answered":
        return "declined"
    return "right" if row.get("keyword_in_answer") else "wrong"


def _set_key(qfile: Path, questions: list[dict]) -> str:
    """Identity of a question set: its file name plus its question texts (rulings do not change it)."""
    digest = hashlib.sha1("\n".join(q["question"] for q in questions).encode("utf-8")).hexdigest()[:10]
    return f"{qfile.name}:{digest}"


def _read_log() -> dict:
    try:
        return json.loads(RUN_LOG.read_text())
    except (OSError, ValueError):
        return {}


def times_run(qfile: Path, questions: list[dict]) -> int:
    return _read_log().get(_set_key(qfile, questions), {}).get("runs", 0)


def log_run(qfile: Path, questions: list[dict], right: int, wrong: int) -> None:
    log = _read_log()
    entry = log.setdefault(_set_key(qfile, questions), {"runs": 0})
    entry["runs"] += 1
    entry["last_run"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entry["last_result"] = {"right": right, "wrong": wrong}
    RUN_LOG.write_text(json.dumps(log, indent=2))
