"""All settings. Change CHAT_MODEL or EMBED_MODEL here."""
import os
from pathlib import Path

EMBED_MODEL = "qwen3-embedding:4b"   # best retrieval on the 70-question set
CHAT_MODEL = "qwen2.5:14b"           # the large model: writing and checking answers, picking passages, study guide, tutor
# The small model for easy stages (query rewrite, follow-up condensing, web query, file descriptions)
# on the "large" profile (over 48 GB) or when named in RAG_STAGE_MODELS; under 48 GB every stage uses
# CHAT_MODEL (measured: a fourth model made Ollama reload models). Not downloaded by install.sh. src/models.py picks the model for every stage from the machine at start
# (RAG_MODEL_PROFILE, RAG_STAGE_MODELS override it; `python src/models.py` shows the plan).
SMALL_MODEL = "qwen2.5:3b"
# Parallel work (src/workers.py): "auto" sizes the CPU pool from the cores and the model-call pool
# from Ollama's OLLAMA_NUM_PARALLEL; 1 = everything one at a time; a number fixes both pools.
PARALLEL = os.environ.get("RAG_PARALLEL", "auto")

# Self-correcting answers (src/selfcheck.py). Support check by a different model than the writer, so
# the writer's blind spots are not repeated by its judge. bespoke-minicheck is a 7B fact-checking
# model (InternLM 2.5 base, license CC BY-NC 4.0: non-commercial use). Downloaded by install.sh.
GRADE_MODEL = "bespoke-minicheck"
GRADE_MODEL = os.environ.get("RAG_GRADE_MODEL", GRADE_MODEL).strip()   # "" = the chat model checks support
OLLAMA_URL = "http://localhost:11434"
# How long Ollama keeps each model loaded after its last use, in seconds (Ollama's own default is
# 5 minutes; a negative value keeps it until Ollama stops). Longer = no slow first answer after a
# pause, but both models hold their memory for that long. `ollama ps` shows what is loaded.
KEEP_ALIVE = int(os.environ.get("RAG_KEEP_ALIVE", "1800"))
# Context window Ollama reserves for each model, in tokens. Ollama loaded both at 32768 on the author's
# Mac (22.5 GB together, near the GPU's share of 32 GB). Our inputs are far smaller: a pick prompt
# is ~400 tokens, a chunk 800 characters. A longer input than this is cut, so
# tests/check_num_ctx.py compares vectors and prompt sizes on the real documents before relying on it.
EMBED_NUM_CTX = int(os.environ.get("RAG_EMBED_NUM_CTX", "2048"))
CHAT_NUM_CTX = int(os.environ.get("RAG_CHAT_NUM_CTX", "8192"))
# Load both models in the background when the chat or MCP server starts (src/warmup.py).
WARMUP = os.environ.get("RAG_WARMUP", "1") != "0"

# Turnkey web: when the documents do not answer, the tutor searches the web by
# itself, and web pages that answered a question (tutor or study guide build) are added to the
# collection automatically, so later answers quote them word for word with their address.
# Every addition is recorded: `python src/project.py undo <collection>` or /library undo reverses it.
# RAG_AUTO_WEB=0 turns both off (the tutor then asks before searching, and nothing is added).
AUTO_WEB = os.environ.get("RAG_AUTO_WEB", "1") != "0"
# The chat and MCP servers check the documents folder before each question and read new,
# changed or removed files (only those are embedded again). RAG_AUTO_RELOAD=0 turns it off.
AUTO_RELOAD = os.environ.get("RAG_AUTO_RELOAD", "1") != "0"
AUTO_WEB_PAGES = 3          # at most this many pages added per question

# Tables (#4): pdfplumber reads each PDF table and adds one line per row, with the column
# headers, after pypdf's page text (src/tables.py). RAG_TABLES=0 = pypdf text only (for A/B tests).
TABLES = os.environ.get("RAG_TABLES", "1") != "0"
# Give pdfplumber only the pages whose drawn shapes could form a ruled table (tables.may_have_table);
# the table rows come out the same, much faster. RAG_TABLE_PREFILTER=0 reads every page.
TABLE_PREFILTER = os.environ.get("RAG_TABLE_PREFILTER", "1") != "0"
# Text of PDF pages: "pdfium" (pypdfium2, about 10 times faster than pypdf; on 2026-12-17 the IRS,
# OpenStax and negative question sets scored 18/2/0, 15/10, 15/16 against 17/2/1, 15/10, 15/16 with
# pypdf) or "pypdf" (the reader before). A change reads every file again once.
PDF_TEXT = os.environ.get("RAG_PDF_TEXT", "pdfium").strip().lower()

# Vector store (#5): where chunks and vectors are kept between starts (src/store.py).
# "lancedb" = a database in STORE_DIR, updated only for new or changed files (src/ingest.py);
# "memory" = everything rebuilt at every start (as before #5). Chosen by tests/test_store.py.
STORE = os.environ.get("RAG_STORE", "lancedb")
STORE_DIR = Path(__file__).resolve().parents[1] / "index_store"

# Several collections (#6, src/library.py): a question goes to the collection whose best chunk
# is closest, if it leads the next one by at least this much; otherwise the user is asked which.
ROUTE_MARGIN = 0.06       # lead below this: search all collections together (chosen from the #6 run)

TOP_K = 5                 # chunks retrieved per query
# Self-correcting loop (src/selfcheck.py), Self-RAG style: grade the shortlisted passages for
# relevance, write, check each sentence with GRADE_MODEL, write once more if a sentence failed,
# then grade whether the answer answers the question; a failed grade rewrites the search query.
# RAG_SELF_CORRECT=0 = the path before (one rewrite, chat model checks support, no extra grades).
SELF_CORRECT = os.environ.get("RAG_SELF_CORRECT", "1") != "0"
SELF_CORRECT_REWRITES = 2      # query rewrites allowed when self-correcting
SELF_CORRECT_MAX_CALLS = 12    # model calls per question; optional steps are skipped past this
# Multi-agent research (src/research.py, `/research <question>`): a planner splits the question,
# gatherers search for each part side by side, an analyst finds agreements, conflicts and gaps,
# a writer writes a report from the quotes, and a checker keeps only sentences the quotes support.
# Depth: quick / standard / deep = 2 / 4 / 6 parts. RAG_RESEARCH_WEB=0: no web search for gaps
# (also off when RAG_AUTO_WEB=0). Past the limits, optional steps (analyst, gap search, web) are skipped.
RESEARCH_DEPTH = os.environ.get("RAG_RESEARCH_DEPTH", "standard").strip().lower()
RESEARCH_WEB = os.environ.get("RAG_RESEARCH_WEB", "1") != "0"
RESEARCH_MAX_CALLS = 150       # model calls per research run
RESEARCH_MAX_SECONDS = 900     # time per research run
# Search the parts side by side (1) or one after another (0, the default). Side by side, the parts are
# at different steps at once, so Ollama needs the chat model, the grader and the embedding model loaded
# together with all their parallel slots; on a 32 GB Mac (2026-12-09) that did not fit, Ollama kept
# swapping models and the run stalled. One after another, each part's own checks still run side by side.
RESEARCH_PARALLEL_PARTS = os.environ.get("RAG_RESEARCH_PARALLEL_PARTS", "0") == "1"
MAX_REWRITES = 1          # how many times the query may be rewritten before asking the user
MAX_CONTEXT_CHUNKS = 12   # cap on chunks searched for sentences, including neighbours

# Sentence picker (step 7)
EVIDENCE_COUNT = 3        # passages shown with each answer (best first)
CLARIFY_MARGIN = 0.03     # passages within this similarity of the best count as "equally close"
KEYWORD_UNITS = 20        # extra candidate sentences from keyword (BM25) search across all documents
RRF_K = 60                # reciprocal rank fusion constant (standard value)
PICK_FROM = int(os.environ.get("RAG_PICK_FROM", "6"))  # the chat model chooses among this many best passing sentences (0 = off)
# How answers are written. "write": the chat model writes a short answer from the shortlisted
# passages, citing them by number; each sentence is checked against the passages it cites and
# dropped if they do not support it; the cited passages are shown word for word as evidence.
# If no sentence survives, the system falls back to "quote". "quote": the old behavior, the
# answer is one passage copied word for word (the model only picks its number).
ANSWER_MODE = os.environ.get("RAG_ANSWER_MODE", "write").strip().lower()
WRITE_MAX_SENTENCES = 3   # the written answer is cut to this many sentences
# Show the chooser the lines around each candidate. Tested 2026-12-03: worse on the
# 70 questions (57 right / 11 wrong vs 61 / 5 without it), so off by default.
PICK_CONTEXT = False
MIN_SIMILARITY = 0.0      # 0 = off. Not yet tuned: set it from the scores in the test output.

PREFIXES = {
    "nomic-embed-text": {"document": "search_document: ", "query": "search_query: "},
}
DEFAULT_PREFIXES = {"document": "", "query": ""}


def prefixes_for(model: str) -> dict:
    return PREFIXES.get(model.split(":")[0], DEFAULT_PREFIXES)
