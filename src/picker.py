"""Step 7: pick answer sentences by meaning, with rule-based safeguards.

No language model is used here. This module:
  1. Splits retrieved chunks into sentence-sized units (keeping a short
     heading such as "Premium plan (annual billing only)" together with the line after it).
  2. Applies rules that embeddings handle badly:
       - condition conflicts (question says Basic, sentence says only Premium)
       - answer type (a "when" question needs a date, a "how many" question a number)
  3. Flags negation ("NOT", "cannot") so disagreeing passages are visible.
  4. Detects when the best passages differ on a condition the question did
     not state, so the system can ask for it. The groups come from the collection's
     data/collection.json (for example plan: Basic or Premium).

Scoring by similarity happens in rag.py, which owns the embedding model.
"""
import re
import threading
from collections.abc import MutableMapping

# Words that change which answer applies. A sentence is rejected when it names a
# different value of a group than the question does and not the question's value.
# Empty by default: each document collection can define its own groups in
# data/collection.json (see collection.py). rag.open_collection() calls configure().
# Shape: {"plan": {"Basic": ["basic"], "Premium": ["premium"]}}
class _Settings(MutableMapping):
    """One of the three settings below. Each thread answering a question has its own copy (set by
    configure()), so the chat server can answer users of different collections side by side; a
    thread that never called configure() (a worker helping an answer) sees the last one configured."""

    def __init__(self, name: str):
        self._name = name
        self._shared: dict = {}

    def _d(self) -> dict:
        mine = getattr(_thread, "settings", None)
        return mine[self._name] if mine is not None else self._shared

    def __getitem__(self, k):
        return self._d()[k]

    def __setitem__(self, k, v):
        self._d()[k] = v

    def __delitem__(self, k):
        del self._d()[k]

    def __iter__(self):
        return iter(list(self._d()))

    def __len__(self):
        return len(self._d())


_thread = threading.local()
CONDITION_GROUPS = _Settings("condition_groups")   # Shape: {"plan": {"Basic": ["basic"], "Premium": ["premium"]}}
# Optional fixed wording per group; without it the question is built from the values.
CLARIFY_WORDING = _Settings("clarify")
# Which files each group applies to; a group missing here (or None) applies to every file.
GROUP_FILES = _Settings("group_files")


def configure(settings: dict) -> None:
    """Use the condition groups of the collection being queried, in this thread (and as the
    default for threads that never configure)."""
    own = {"condition_groups": dict(settings.get("condition_groups", {})),
           "clarify": dict(settings.get("clarify", {})),
           "group_files": dict(settings.get("group_files", {}))}
    _thread.settings = own
    for name, holder in (("condition_groups", CONDITION_GROUPS), ("clarify", CLARIFY_WORDING),
                         ("group_files", GROUP_FILES)):
        holder._shared = own[name]


def applies(group: str, file: str | None) -> bool:
    """Does this condition group apply to passages from this file?"""
    files = GROUP_FILES.get(group)
    return files is None or file is None or file in files

_MONTHS = r"january|february|march|april|may(?=\s*\d)|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
_DATE = re.compile(rf"\b({_MONTHS})\b|\b\d{{1,4}}[./-]\d{{1,2}}([./-]\d{{1,4}})?\b", re.I)
_NUMBER = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|single|double|half|both|once|twice)\b", re.I)
_YEAR = re.compile(r"\b20\d{2}\b")
_NUMWORD = r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|a few"
_DURATION = re.compile(rf"\b({_NUMWORD})\s+(business\s+)?(day|week|month|year|hour)s?\b", re.I)
_NEGATION = re.compile(r"\b(not|no|never|cannot|neither|nor|none|without)\b|n't\b|\bnon-", re.I)

# Only explicit wording triggers an answer-type rule. Bare "when" or "fee" does not,
# because the answer is often a condition ("after the fee is paid") rather than a value.
_DATE_Q = re.compile(r"^\s*(when|what is|what's|what are)\b.*\bdeadlines?\b|\b(what date|which date|by when|by what date|due date)\b", re.I)
_NUMBER_Q = re.compile(r"\b(how many|how much|how long|how often|percent|percentage|minimum|maximum)\b|%", re.I)

# A line starts a new unit when it begins with one of these markers.
_MARKER = re.compile(r"^\s*([▶►•※*\-–·■□○●◆◇]|[➀-➓❶-❿①-⑳]|\(?\d{1,2}[.)]|\(?[A-Za-z][.)]\s|Q\d*[.:)]|A\d*[.:)]|[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ])")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z※▶*\"“(])")
MAX_UNIT_CHARS = 450


def collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _has_letters(text: str, n: int = 4) -> bool:
    return len(re.findall(r"[A-Za-z]", text)) >= n


MAX_ROW_CHARS = 700   # a table row is kept whole up to this length (tables.MAX_ROW_CHARS)
_ROW = re.compile(r"^[^|]{1,120} \| \S.*?(: |; )\S")


def is_table_row(line: str) -> bool:
    """A table row as written by tables.py ("ANNUAL | Renewal Date: Mar. 1 2027; ...")."""
    return bool(_ROW.match(line))


def split_units(text: str) -> list[str]:
    """Split one chunk into sentence-sized units, joining wrapped PDF lines.

    A line is joined to the previous one unless it starts with a list or
    heading marker, or the previous line ended a sentence. This keeps
    "▶ Premium plan (annual billing only)" with the sentence that follows it, and
    rejoins sentences that the PDF broke across lines.
    """
    units: list[str] = []
    rows: set[str] = set()
    current = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if is_table_row(line):
            # A table row from tables.py is one complete unit: never joined or split.
            if current:
                units.append(current)
            units.append(line)
            rows.add(line)
            current = ""
            continue
        starts_new = bool(_MARKER.match(line)) and _has_letters(current)
        ended = current.rstrip().endswith((".", "!", "?", ":"))
        if current and (starts_new or ended):
            units.append(current)
            current = line
        else:
            current = f"{current} {line}".strip()
    if current:
        units.append(current)

    out: list[str] = []
    for u in units:
        if u in rows:
            out.append(collapse(u)[:MAX_ROW_CHARS])
            continue
        parts = _SENT_SPLIT.split(collapse(u)) if len(u) > MAX_UNIT_CHARS else [collapse(u)]
        for p in parts:
            p = p.strip()
            if _has_letters(p) and len(p) >= 15:
                out.append(p[:MAX_UNIT_CHARS * 2])
    return out


QUESTION = "passage is a question, not an answer"
HEADING = "passage is a heading"
LIST_INTRO = "passage only introduces a list"
TOO_SHORT = "passage is too short to answer"


# Words that open a question. A line that starts with one and ends with "?" is a question.
_Q_WORD = r"(what|which|who|whom|whose|when|where|why|how|is|are|was|were|can|could|do|does|did|will|would|should|shall|may|might|must|has|have|had)"
# "Extensibility Can new features be added?": a short label, then a question that starts
# with a capital letter. In a table (pypdf flattens the cells) the label is the answer to
# "Which design consideration asks ...?", so the line is kept as a candidate.
_LABELLED_Q = re.compile(r"^([A-Z][\w/&()-]*(?:\s+[\w/&()-]+){0,2})\s+(?=[A-Z])(?i:" + _Q_WORD + r")\b")
_STARTS_Q = re.compile(r"^\s*(?:[\d.]+\s+)?" + _Q_WORD + r"\b", re.I)


def _labelled_question(u: str) -> bool:
    """True for a table row such as "Auditing Can actions and processes be reconstructed?",
    or tables.py's "Table | Property: Auditing; Question: Can ...?". False for a plain
    question, a numbered heading ("6.1 What Is an Operating System?") or a sentence."""
    if is_table_row(u):
        return True
    if _STARTS_Q.match(u):
        return False
    m = _LABELLED_Q.match(u)
    return bool(m) and not re.search(r"[.:;,!]", m.group(1))


def structural_issue(unit: str) -> str | None:
    """Headings, FAQ questions and list introductions score high on similarity
    because they repeat the question's words, but they never contain the answer."""
    u = unit.strip()
    words = len(u.split())
    if u.endswith("?") and not _labelled_question(u):
        return QUESTION
    if u.endswith(":"):
        return LIST_INTRO
    if words < 4:
        return TOO_SHORT
    # "Label: value" lines ("- Application portal: https://...", "TOEIC 720") hold
    # answers, so a short line with a link, email or number is not a heading.
    has_value = bool(re.search(r"https?://|www\.|\S+@\S+|\d", _ENUM.sub("", u)))
    if words <= 8 and not u.endswith((".", "!", ")", "?")) and not has_value:
        return HEADING
    return None


def candidate_units(text: str) -> list[dict]:
    """Units of one chunk, plus a heading or list introduction joined to the unit
    that follows it, so "Reference letters should include the following:" is
    offered together with the list it introduces."""
    units = split_units(text)
    out = [{"text": u, "pair": False, **_context(units, i, i)} for i, u in enumerate(units)]
    for i, u in enumerate(units[:-1]):
        if structural_issue(u) in (HEADING, LIST_INTRO):
            out.append({"text": f"{u} {units[i + 1]}", "pair": True, **_context(units, i, i + 1)})
    return out


CONTEXT_CHARS = 200


def _context(units: list[str], first: int, last: int) -> dict:
    """The lines around a unit, so the chooser can see which question or heading
    it belongs to. Context is shown to the model only; the answer stays the unit."""
    before = " ".join(units[max(0, first - 2):first])[-CONTEXT_CHARS:]
    after = units[last + 1][:CONTEXT_CHARS] if last + 1 < len(units) else ""
    return {"before": before, "after": after}


def _values_in(text: str, group: str) -> set[str]:
    low = text.lower()
    found = set()
    for value, words in CONDITION_GROUPS[group].items():
        if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words):
            found.add(value)
    return found


def question_conditions(question: str) -> dict[str, set[str]]:
    conds = {g: _values_in(question, g) for g in CONDITION_GROUPS}
    conds["year"] = set(_YEAR.findall(question))
    return {g: v for g, v in conds.items() if v}


# "What is the joining fee?" needs a money amount, not just any sentence about the fee.
# "How much" asks for money only when the question is about money: "How much memory
# do 64 TLB entries cover?" asks for a quantity (a number), not a currency amount.
_MONEY_WORDS = r"(fee|fees|cost|costs|price|prices|tuition|charge|charges|pay|paid|spend|owe|refund|salary|wage|wages|rent|fine)"
_AMOUNT_Q = re.compile(r"^\s*(how much\b(?=.*\b" + _MONEY_WORDS + r"\b)|what(?:'s| is| are| will be)?\s+(?:the\s+)?(?:[\w-]+\s+){0,3}(fee|fees|cost|costs|price|tuition|charge))\b", re.I)
# A money amount or a rate: a currency symbol or code, "%", or an explicit "nil".
_CURRENCY = re.compile(r"\b(USD|KRW|EUR|GBP|INR|JPY|CNY|AUD|CAD|SGD|Rs\.?|rupees?|won|dollars?|euros?|pounds?|yen|percent|per cent|nil)\b|[$₩€£¥₹%]", re.I)
# "What is the top ranking ...?" needs a number.
_RANK_Q = re.compile(r"^\s*what\b.*\b(ranking|rank|percentile|gpa|score|grade point)\b", re.I)
# List numbering ("1)", "①", "Step 9", "Note 4") is not an answer value.
_ENUM = re.compile(r"^\s*(\(?\d{1,2}[.)]|[①-⑳➀-➓❶-❿]|(step|note)\s+\d+)\s*", re.I)

# "What share of the cost", "what percentage of the fee": a part of an amount, not an amount.
_SHARE_Q = re.compile(r"\b(share|portion|part|fraction|proportion|percentage|percent|half)\s+of\b", re.I)

_YES_NO_Q = re.compile(r"^\s*(is|are|can|could|does|do|did|will|should|must|may|has|have)\b", re.I)


def expected_type(question: str) -> str | None:
    """'date' or 'number' when the question asks for one. Yes/no questions ask for neither."""
    if _YES_NO_Q.search(question):
        return None
    if _SHARE_Q.search(question):
        return None          # "What share of the cost ...?" asks for a part ("more than half"), not a price
    if _AMOUNT_Q.search(question):
        return "amount"
    if _NUMBER_Q.search(question) or _RANK_Q.search(question):
        return "number"
    if _DATE_Q.search(question):
        return "date"
    return None


def is_negated(text: str) -> bool:
    return bool(_NEGATION.search(text))


def check(question: str, unit: str, file: str | None = None) -> list[str]:
    """Return the reasons a unit cannot answer the question. Empty means it passes.
    `file` is the unit's source file: per-file condition groups apply only to their own files."""
    reasons = []
    issue = structural_issue(unit)
    if issue:
        reasons.append(issue)
    for group, wanted in question_conditions(question).items():
        if group != "year" and not applies(group, file):
            continue
        have = set(_YEAR.findall(unit)) if group == "year" else _values_in(unit, group)
        if have and not (have & wanted):
            reasons.append(f"{group} conflict: question says {sorted(wanted)}, passage says {sorted(have)}")
    kind = expected_type(question)
    # A year on its own ("Spring & Fall 2027") is not treated as a date or a number.
    no_years = _YEAR.sub(" ", _ENUM.sub("", unit))
    if kind == "date" and not (_DATE.search(no_years) or _DURATION.search(no_years)):
        reasons.append("question asks for a date, passage has none")
    if kind == "amount" and not _CURRENCY.search(unit):
        reasons.append("question asks for an amount, passage has no currency")
    if kind == "number" and not _NUMBER.search(no_years):
        reasons.append("question asks for a number, passage has none")
    return reasons


def needs_clarification(question: str, top_units: list) -> str | None:
    """If the question leaves a condition open and the best passages differ on it, ask.
    top_units: passage texts, or (text, file) pairs so per-file groups count only their own files."""
    asked = question_conditions(question)
    for group in CONDITION_GROUPS:
        if group in asked:
            continue
        seen = set()
        for u in top_units:
            text, file = u if isinstance(u, tuple) else (u, None)
            if not applies(group, file):
                continue
            vals = _values_in(text, group)
            if len(vals) == 1:
                seen |= vals
        if len(seen) >= 2:
            return CLARIFY_WORDING.get(group) or f"Which {group} do you mean: {' or '.join(sorted(seen))}?"
    return None
