# Local Document Library

> **This is the `v2` development branch.** It holds the work after the published articles: a self-correcting answer loop, a model per stage, parallel workers, faster PDF reading and experimental research reports. The code the articles describe is on `main` and at the tag [`articles-v1`](../../tree/articles-v1). After cloning, run `git checkout v2` to use this version.

A private document library that runs on your own machine. You drop in PDFs, Word files, text or saved web pages, then ask questions. You get a short answer in plain words, and under it the passages it rests on, copied word for word with the file and page, so you can check it. When the documents don't answer, it says so instead of guessing.

Everything runs locally with [Ollama](https://ollama.com). No cloud service or paid AI subscription is needed.

## What it does

- **Answers you can check.** Search finds the closest passages by meaning and by keywords, and rules drop the ones that can't be the answer. A local model writes a short answer from the best six and cites them by number. Each sentence is then checked: it must cite a passage, every number in it must appear in what it cites, and the model is asked again whether the cited passages state it. Sentences that fail are left out. Under the answer are its pages; reply **evidence** to see the cited passages word for word (`RAG_SHOW_EVIDENCE=1` shows them under every answer). Every reply to a question ends with how long it took (`RAG_SHOW_TIME=0` leaves it out). If the answer rests on a table row, the row is quoted as is, because models can attach a table value to the wrong conditions. If no sentence survives, it falls back to quoting the single best passage. `RAG_ANSWER_MODE=quote` gives quotes only, the original behavior.
- **A model per stage, and parallel work sized to the machine.** At start the app reads the machine (memory, CPU cores, GPUs) and the models installed in Ollama, and picks the model for each stage (`src/models.py`): on machines with more than 48 GB, easy stages such as query rewrites run on a small model (`qwen2.5:7b`), with a cascade to the large model when the small one's rewrite still finds nothing. Below that, every stage uses the chat model: on a 32 GB Mac a fourth model made Ollama unload and reload models, which was slower and, for the grades, less accurate. The plan is printed at start (`python src/models.py`) and recorded in every trace. Independent work runs side by side (`src/workers.py`): PDF tables and OCR on all performance cores (a 56 MB book with tables and scanned pages: 57 s on one core, 29 s on a 32 GB Mac's four performance cores, same output), and independent model calls (each sentence's support check, study-guide questions) on as many requests as Ollama serves at once (`OLLAMA_NUM_PARALLEL`, 1 by default; with 4, 15 study-guide questions took 167 s instead of 238 s, same answers). Steps that depend on each other stay in order.
- **Answers that correct themselves.** In the style of Self-RAG, the system grades its own steps and retries when a grade fails (`src/selfcheck.py`). The chat model first grades which shortlisted passages actually help, and only those go to the writer. Each sentence of the answer is then checked by a different model, [bespoke-minicheck](https://ollama.com/library/bespoke-minicheck) (a 7B fact-checking model, licensed CC BY-NC 4.0 for non-commercial use), so the writer does not grade its own work. If a sentence fails, the writer tries once more and is told which sentence failed. Last, the chat model grades whether the answer gives what was asked: "no" sends the search back with a rewritten query (up to two rewrites); "partly" is only recorded in the trace, because it proved unreliable. A budget of about 12 model calls per question stops the loop from running away, and every grade is in the trace. `RAG_SELF_CORRECT=0` turns it off and gives the path from before. The checks test whether the documents state something, not whether it is true, so a false fact planted in a document still passes.
- **Research reports (experimental).** `/research <question>` (in the tutor, the chat server and `python src/skills.py`) or `python src/research.py "<question>"` turns a broad question into a short report. Five "agents", each the local chat model with one job, are run by a plain Python coordinator (`src/research.py`): a planner splits the question into 2, 4 or 6 parts (`quick`, `standard`, `deep`); gatherers search for every part side by side with the normal answer pipeline and hand back only quotes with file and page; an analyst lists where the quotes agree, differ and leave gaps, and each gap is searched once more (then on the web, adding the pages as one change that `/library undo` reverses); a writer writes the report citing quotes as Q1, Q2...; a checker keeps only sentences the cited quotes state. The shared state is saved after every step in `research/<run>/state.json`, so `/research resume <run>` finishes a run that stopped. A question that asks for one fact is answered the normal way. All agents are the same model, so any gain can only come from the structure. Measured on a 32 GB Mac (`tests/check_research.py`, 10 broad questions on the public documents plus 2 they do not answer, run once): the report held 20.7% of the key facts against 14.0% for the single answer, and 41.3% counting the quotes shown under it (20.7% for the single answer); both declined the 2 unanswerable questions; median 107 s and 11.7k tokens per question against 14 s and 1.7k. That missed the bar set before the run (15 points better), so it stays experimental: gathering finds twice the facts, but the writer turns them into general sentences. The parts are searched one after another: side by side, the chat model, the grader and the embedding model did not fit in 32 GB together and Ollama stalled (`RAG_RESEARCH_PARALLEL_PARTS=1` turns it back on for larger machines).
- **Questions about a whole document.** "List the table of contents", "what chapters does this book have" or "what does this book cover" have no single passage that answers them, and word matches mislead (a contents question once matched "order book"). These are spotted first (`src/outline.py`: a word test, confirmed by one model call unless the question is short or says "table of contents") and answered from the document's outline: its PDF bookmarks, else its contents page (printed page numbers are moved to the PDF's own pages), else its chapter headings; this works on OCR'd scans too. "What does it cover" gets a short answer written from the outline and each chapter's opening lines, checked sentence by sentence, followed by the outline. With several documents and none named, it asks which one; in multi-user mode "this book" means your newest own document. None of the 166 questions in the public test sets is caught by the word test. `RAG_OVERVIEW=0` turns it off.
- **"How does X work" from the chapter about X.** Six short sentences can explain a fact, not a design, and for a broad question the closest lines are often titles and page headers. So when a question asks how something works, or to explain or describe it, and that thing names a chapter or section in a document's outline, the writer reads that chapter's passages closest to the question (about 3,000 words, page headers left out, `src/topic.py`) and writes up to 12 sentences, each checked against the passages it cites. Otherwise the usual search runs. Page headers and footers (lines with a page number repeated on 3 or more pages) are also left out of the candidate sentences everywhere. None of the 166 public test questions takes this path. `RAG_OVERVIEW=0` turns it off with the outline answers.
- **Chapter summaries, made ahead of time.** "Summarize the chapter on X" (or "chapter 2") reads the whole chapter (`src/summary.py`): the model writes notes on each part of about 1,800 words, then a 12 to 20 sentence summary under short headings in the chapter's order, and each sentence is checked against the parts its notes come from. Asking for a diagram adds a Mermaid diagram drawn from the same notes, which Open WebUI draws in the chat; it is marked as not checked. Summaries are saved with the index (deleted with their user) and made for every chapter in the background after a library opens, while no question is waiting, so most summary questions are answered at once. `RAG_PRESUMMARIZE=0` turns the background work off.
- **Repeated questions answered from memory (reads first).** A question asked again (ignoring case, punctuation, "please" and British -ise spellings, but not numbers) is answered from saved answers in both modes. A document that changed on disk but is not indexed yet turns saved answers off until it is, so an answer about its old version is never served or saved; after indexing, a fresh set starts.
- **Long replies never block.** Every chat reply is worked out in a background job (`src/jobs.py`). A long one (a chapter summary not made yet, a research run, re-reading changed documents) shows a "still working" line with its current step about every 30 seconds, keeps running if you close the chat, and asking the same question in the same chat gets its result (or its progress) instead of a second run. Clients that do not stream are told to ask again after `RAG_NONSTREAM_WAIT` seconds (50). In multi-user mode, changed common documents are re-read in the background while everyone keeps the version read before (`RAG_COMMON_RELOAD=now` for the old wait); saved answers are not used until the new version is ready.
- **Other agents can use it (A2A, experimental, off by default).** With `RAG_A2A=1` and `pip install -e ".[a2a]"` (the Apache-2.0 `a2a-sdk`), the server is also an [A2A](https://a2a-protocol.org) agent: its card at `/.well-known/agent-card.json` lists three skills (ask, summarize a chapter, research), and a message sent to `/a2a` becomes a task that reports its current step while it works and ends with the answer (and the quotes, when there are any) as artifacts. Tasks wait their turn in the same queue as chat questions. The API key is required; in multi-user mode the caller must also send the signed user token, and only that user's documents are searched. Agents can only ask questions or `/research`, never run library commands. Try it with `.venv/bin/python scripts/a2a_client.py "your question"`. Research can also hand its searches to such agents (`python src/research.py --agents http://127.0.0.1:8000#as=admin@localhost,http://127.0.0.1:8000#as=localuser@localhost "question"`): every part goes to every agent as a task, each agent searches only what its user may see and sends back its quotes as data, and the planner, analyst, writer and checker run in the coordinator; an agent that fails is listed in the report. `tests/check_a2a_research.py` compares it with research in one process.
- **Many document types.** PDF (text or scanned), Word (.docx), text and Markdown, plus (`src/formats.py`, Python's standard library only): EPUB books (cited by chapter, and their own table of contents answers "list the contents"), HTML pages, OpenDocument text (.odt), PowerPoint (.pptx, cited by slide), CSV and TSV (rows written out with their column names, cited by rows), pictures of pages (.png, .jpg, .tiff, read by Tesseract OCR) and Kindle books (.mobi, .azw, .azw3) without copy protection, converted to EPUB by calibre's `ebook-convert` when calibre is installed (`brew install --cask calibre`). Copy-protected (DRM) books cannot be read.
- **Asks for missing context.** When the answer depends on a detail you didn't give (a plan, a region, a year), it asks for that detail.
- **Several collections.** One folder per subject. Questions are routed to the right one, or searched across all when it's unclear.
- **Study guides and a tutor.** Turns a textbook into topics, key ideas, terms and quizzes, each with a page and a supporting quote, plus a terminal tutor that grades your answers against the book.
- **Interfaces.** Terminal, an OpenAI-compatible chat server (works with Open WebUI), an MCP server, and skills (`SKILL.md` folders) run by your local model.
- **Web pages as sources.** Optional web search and page import, with robots.txt respected and one undo per change.
- **Observability.** A trace log of every answer, a `doctor` report on where the time goes, and an offline dashboard.

## Quick install (macOS and Linux)

1. Get this folder and run the installer:

   ```bash
   git clone <this repository>
   cd local-document-library
   scripts/install.sh
   ```

2. Start it:

   ```bash
   scripts/start.sh
   ```

   The terminal shows progress while new documents are read and indexed (a large book can take several minutes the first time; later starts reuse the work, even after a stop part-way). Then your browser opens a chat (Open WebUI) with the model `document-search` already selected. Sign in as `admin@localhost` with the password in `.install/webui-login.txt`, which only your user account can read. Press Ctrl+C in the terminal to stop.

The installer sets up everything, including [Ollama](https://ollama.com) and the three models if you don't have them: on a Mac with Homebrew it runs `brew install --cask ollama-app`; on a Mac without Homebrew it downloads the Ollama app from Ollama's GitHub releases into Applications; on Linux it runs Ollama's official install script, which asks for your password because it installs into `/usr` and adds a background service. If you already have Ollama, it is used as is. To install Ollama yourself instead, use `scripts/install.sh --no-ollama-install`.

The installer also adds a sample document (IRS Publication 501) to `data/` if you have none, so you can try it straight away: ask "What is the standard deduction for married filing separately?". Put your own PDFs, Word files, text or Markdown in `data/`; they are read and indexed at the next start.

**Install and uninstall are safe to repeat.** `scripts/install.sh` skips finished steps. It needs Python 3.11 or 3.12 (the versions Open WebUI 0.13.5 supports; on a Mac: `brew install python@3.12`). Everything it creates stays inside this folder: the packages, installed with pip into a virtual environment in `.venv/`, pip's download cache in `.install/`, Open WebUI 0.13.5 in `.webui/`, and Open WebUI's data in `.webui-data/`. It never changes your shell profile, PATH or system Python. An older install made with uv is upgraded in place (pip is added to its environments). The only things outside the folder are Ollama and its three models.

`scripts/uninstall.sh` first lists what it will remove and what it will keep, then asks before deleting anything (add `--yes` to skip the question). By default it removes the app's software, the search index and the logs, and keeps your documents in `data/` and `collections/`, your Open WebUI chat history in `.webui-data/`, and Ollama with its models. Reinstalling picks the chat history up again. `scripts/uninstall.sh --all` is the complete removal: it also deletes the chat history and the app's three models, and Ollama itself if the installer put it there. Your documents are kept either way; delete the folder afterwards to remove everything.

Requirements: macOS 14 (Sonoma) or newer, or Linux; `curl`; and about 16 GB of memory (the embedding and chat models use about 13 GB while running and the answer checker about 5 GB more, not yet measured together; developed on a 32 GB Mac). Disk: several GB for Open WebUI and its dependencies (about 8 GB on Linux in our test; not yet measured on a Mac), plus about 17 GB for the models. Windows is untested. `scripts/install.sh --no-webui` skips Open WebUI if you only want the terminal, the MCP server or another chat client.

Optional: Tesseract and Poppler for scanned PDFs (OCR), for example `brew install tesseract poppler`.

### Manual install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
ollama pull qwen3-embedding:4b
ollama pull qwen2.5:14b
```

Extras: `ocr`, `docx`, `chat`, `mcp`, `web`, or `all`.

## Terminal use

```bash
.venv/bin/python src/answer.py data "What does the document say about X?"
```

For several collections, make one folder per subject under `collections/` and point the tools at `collections`.

More: [chat server](docs/chat.md), [MCP server](docs/mcp.md), [skills and web import](docs/skills.md).

## Settings

Settings live in `src/config.py`, and most can be overridden with environment variables, for example `RAG_ANSWER_MODE=quote` (word-for-word answers only), `RAG_AUTO_WEB=0` (no automatic web search), `RAG_TRACE=0` (no trace log), `RAG_STORE=memory` (no on-disk index), `RAG_SELF_CORRECT=0` (no self-correcting loop), `RAG_GRADE_MODEL=` (empty: the chat model checks support itself, no extra model), `RAG_MODEL_PROFILE=single` (the large model for every stage; also `small`, `standard`, `large`), `RAG_STAGE_MODELS="rewrite=qwen2.5:7b"` (a model for a named stage), `RAG_PARALLEL=1` (everything one at a time), `RAG_RESEARCH_DEPTH=deep` (research depth), `RAG_RESEARCH_WEB=0` (no web search for research gaps). `RAG_TABLE_PREFILTER=0` reads every PDF page with the table reader; by default only pages whose drawn lines can form a table are read (same table rows; a 939-page textbook's tables in 4 s instead of 33 s on 4 cores). PDF text is read with PDFium (about 10 times faster than pypdf, same accuracy on the public question sets); `RAG_PDF_TEXT=pypdf` gives the reader from before.

Each collection can have a `collection.json` with a description, a one-line "about" per file, and optional condition groups. See the docstring in `src/collection.py`.

## Tests

Offline tests need no Ollama:

```bash
for t in test_picker_rules test_join test_write test_reload test_security test_progress test_commands test_collection_files test_tables test_library test_trace test_doctor test_skills test_tutor test_keepalive test_store test_injection test_selfcheck test_models test_workers test_research test_multiuser test_scaleout test_outline test_formats test_topic test_jobs test_a2a test_a2a_research; do python tests/$t.py; done
```

`tests/test_generation.py` measures accuracy against the real models. Public test documents and question sets are in [`tests/public/`](tests/public/SOURCES.md): an IRS publication (included) and an OpenStax textbook chapter (a script makes it from the book). For your own documents, write your own question files; they stay local (`.gitignore`).

## Measured results

On one 32 GB Mac with `qwen2.5:14b` and `qwen3-embedding:4b`, on a held-out set run once (`mixed_heldout3_questions.json`: 20 answerable questions about the IRS publication and the OpenStax chapter, plus 5 that neither answers), in written-answer mode:

- 18 of 20 answered correctly, 1 wrong, 1 declined although the answer was in the document. Graded by hand, because keyword matching undercounts correct written answers.
- 5 of 5 unanswerable questions declined.
- Median time per question 7.2 seconds, about 880 chat tokens.

One set of 25 questions on two documents is a small sample, so treat these as indicative. Known weak spots: a sentence with the right answer sometimes ranks below the six the model sees, and on development questions the model once attached a table value to the wrong conditions, which led to the table-row rule above (added after this run).

## Privacy

Your documents, indexes, logs and question files are listed in `.gitignore` and never leave your machine. `python scripts/privacy_scan.py` checks the repository for personal paths, email addresses and any terms you list in `scripts/private_terms.txt` (also ignored).

## Security

Both servers listen only on this computer (127.0.0.1). Web pages open in your browser can reach 127.0.0.1 too, so:

- Open WebUI requires a sign-in. `scripts/start.sh` makes one account with a random password and turns off sign-up. It only accepts browser requests from its own address.
- The document server accepts requests only from Open WebUI, which gets a random key made for this install (`.install/api_key`). It refuses requests addressed to any other host name (DNS rebinding), browser requests from other sites, and request bodies that are not JSON.
- Adding or crawling a web page refuses private and local network addresses.
- Fetched web pages are saved as text and never run. Text in a document or web page can still mislead the model, which is why every answer names its pages and shows the quoted evidence on request.
- Text in a document or web page that speaks to an AI instead of the reader ("ignore previous instructions", "note to AI assistants", a fake system message) is never used as evidence; the reply lists it with a warning. Every prompt tells the model that passages are data, not instructions. Images, links and HTML in replies are shown as plain text, so a document cannot make the chat window fetch anything. `tests/injection_redteam.py` measures this with the real model.

`scripts/uninstall.sh` removes the key and the saved password with the rest of `.install/`; `scripts/start.sh` makes new ones next time. `scripts/uninstall.sh --all` also removes the account and Open WebUI's chats in `.webui-data/`.

## Several users (experimental, phase 1)

`RAG_MULTIUSER=1 scripts/start.sh` serves several people from one machine:

- Documents live in `library/common/<collection>/` (everyone searches these) and `library/users/<key>/` (one person's own documents; nobody else searches them). `RAG_LIBRARY_DIR` moves the folder.
- People sign in to Open WebUI; add them in its Admin Panel > Users. Open WebUI tells the document server who is asking, and the server trusts that only on calls carrying its own key.
- `/library add <web address>` saves a page to your own documents. Only admins (`RAG_ADMINS=you@example.org`, a comma-separated list of sign-in emails) add to common: `/library add common <file or address>` or `/library add <collection> ...`. You can also copy files into `library/common/<collection>/` yourself, and add files to one person's own documents with `python src/tenancy.py add <their email> <file>` (after they have asked one question; `python src/tenancy.py users` lists people and folders).
- Each person's documents have their own index, so one person's search cannot reach another's. `tests/test_multiuser.py` tries every route to check it.
- `RAG_USER_RATE` limits questions per person per minute (default 20). An answer to a question that only touched the common library is kept for a day (`RAG_ANSWER_CACHE_SECONDS`, 0 = off), so the same question from someone else costs no model time.
- `RAG_VALKEY_URL=valkey://localhost:6379/0` (with `pip install valkey`) keeps those counters and answers in Valkey, shared by several server instances. Without it they live in the server's memory.
- Open WebUI signs who is asking (a token made with a secret that start.sh keeps in `.install/user_jwt_secret`), and the server accepts only signed users, so even the API key alone cannot pose as someone else. An Open WebUI admin is an admin here too.
- `RAG_INSTANCES=2` (with `RAG_VALKEY_URL`, and `brew install valkey nginx`) runs two document servers behind a local nginx, which sends each question to the less busy one, plus an indexing worker (`src/indexer.py`) that reads uploads in the background. Only one process writes an index at a time (`src/locks.py`); the others wait and then read it.
- `deploy/nginx.conf.example` shows a reverse proxy in front of Open WebUI with HTTPS and rate limits, for when other machines need to reach it.

- **Deleting a user in Open WebUI (Admin Panel > Users) permanently deletes that user's private documents**, their index, study guides, research runs and cached answers. start.sh installs an Open WebUI event function (`scripts/openwebui_user_events.py`) that tells this server the moment a user is deleted; if the server was down then, the next start finds and deletes the leftovers (it compares Open WebUI's user list with the user folders, and deletes nothing if that list looks incomplete). The common library is not affected.
- Files attached in Open WebUI's chat window go to the sender's own documents (with page numbers): start.sh sets Open WebUI's external document loader to this server, so a file is handed over the moment it is attached and indexing starts at once (Open WebUI never reads it itself), and installs a small filter (`scripts/openwebui_upload_filter.py`) that keeps Open WebUI from adding the file's text to the question. Limits: `RAG_UPLOAD_MAX_MB` per file (150), `RAG_USER_MAX_MB` per person (500).
- Several questions are answered at once (`RAG_CONCURRENT`, default Ollama's parallel slots); more wait in a queue where people take turns, at most 3 waiting each (`RAG_QUEUE_PER_USER`). `tests/check_load.py` measures it on the real models.

- `/study-guide my-documents` builds a guide of your own documents; a common collection has one shared guide, built once by an admin (`/study-guide <collection>`) and read by everyone. `/research` keeps each person's runs apart. At most one guide build or research run goes at a time (`RAG_LONG_JOBS`), and none starts while questions are waiting.

Not yet in this mode: `/web-import` (use `/library add`) and skill management. The design and the next phases: the multi-user design review.

## Status

A personal learning project, built step by step with an AI assistant and measured at each step. Single-user by default; several users is experimental. Expect rough edges.
