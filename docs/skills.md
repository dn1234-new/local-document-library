# Skills

Skills are reusable workflows in the open Agent Skills format: a folder with a `SKILL.md` file
(https://agentskills.io/specification). This app runs them with your local Ollama model. It needs
no Claude or Codex.

## Use them

They work in three places:

- **The tutor:** `python src/tutor.py physics`, then type `/skills`.
  - Each `/...` line is one command, and you stay at the `study>` prompt.
  - `help` (or `/help`) lists every command.
  - A line that is a question (it ends with `?` or has 3 or more words) is asked, like `ask`.
  - `quit` (or `/quit`, or Ctrl+C at the prompt) leaves.
  - Ctrl+C during a quiz or a long step goes back to the prompt.
- **Open WebUI**, through `python src/server.py`: type `/skills` in the chat. If the chat box keeps `/` for its own prompts, use `!skills`.
- **The terminal:** `python src/skills.py /skills`.

| Command | What it does |
|---|---|
| `/skills` | Lists the skills (built-in and yours). |
| `/skills show <name>` | Prints a skill's `SKILL.md` and says what kind it is. |
| `/skills new <what it should do>` | The model drafts a skill and shows it. It is saved only after you say yes. |
| `/skills add <GitHub link, folder or .zip>` | Installs a skill. It shows the full text and is saved only after you say yes. |
| `/skills off <name>`, `/skills on <name>` | Switches a skill off or on. Nothing is deleted. |
| `/<name> <request>` | Runs a skill. |

New or edited skills work at once, with no restart.

## Built-in skills

The built-in skills live in `.agents/skills/`.

- **`/ask-documents <question>`**
  - Answers from your documents, a short written answer with the cited passages word for word, with file and page.
  - Add `@collection` to choose the collection yourself.
- **`/study-guide <project>`**
  - Shows the study path.
  - If the project has no guide yet, it offers to build one.
- **`/library ...`** adds, lists, removes and undoes sources (files and web pages) in a collection. `/web-import` is the same skill (see below).

## Your skills

Your skills live in `~/.agents/skills/<name>/SKILL.md`. To use another folder, set `RAG_SKILLS_DIR`.

What a skill can do here:

- A skill is **instructions only**. The model follows them and can call two read-only tools:
  - `search_documents`
  - `list_documents`
- It cannot run commands, run scripts, write files or open web pages.
- Its reply is labelled as written by the model. The document quotes it used are listed below the reply, with file and page.

Skills are refused when they need their own scripts. The app checks for these signs:

- program files in the folder;
- shell code blocks;
- "run python ..." steps;
- `allowed-tools: Bash`.

Running scripts is a later phase.

Other kinds of skill:

- **Coding guides for libraries**, such as Scrapling's official skill, can be installed. The app warns you that they are meant for coding agents.
- **A skill with the same name as a built-in one** is not used.

### Installing from GitHub

```
/skills add https://github.com/<owner>/<repo>/tree/<branch>/<folder-with-SKILL.md>
```

- Only that folder is downloaded: at most 50 files and 2 MB.
- If you give a whole repository that holds several skills, the app lists their folder links so you can pick one.
- Without a token, GitHub allows about 60 API calls an hour. Set `GITHUB_TOKEN` to raise that limit.
- A branch name that contains `/` is not supported. Use a link to a simple branch or to a commit.

## The library: adding sources, and undo

Web pages need Scrapling: `pip install "scrapling[rag]"`. Tested with Scrapling 0.5.2 (on Python 3.14).

Everything here runs at once, with no "are you sure?" question. Undo is the safety net.

| Command | What it does |
|---|---|
| `/library <collection> <url or file>` | Adds one web page or one file. In the tutor, `/library <url>` adds to the current project. |
| `/library crawl <collection> <url> [N]` | Adds the page and up to N-1 linked pages under it (at most 20). |
| `/library refresh <collection>` | Fetches the saved pages again and updates only the ones that changed. |
| `/library list <collection>` | Lists the files and web pages, marks the ones added automatically, and shows the last change. |
| `/library remove <collection> <file>` | Moves one file or saved page out, to `removed/<collection>/`. |
| `/library undo <collection>` | Reverses the last add, crawl, refresh, remove or study-guide build. Run it again to step back further. |
| `/library help` | Shows these commands. |

`/web-import` takes the same commands. The same things work from the terminal:

```
python src/project.py add physics ~/Books/notes.pdf
python src/project.py add physics https://example.edu/notes/zener.html
python src/project.py sources physics
python src/project.py remove physics web/example.edu-notes-zener.md
python src/project.py undo physics
```

**Automatic web search (on by default).** When the tutor's `ask` finds nothing in the book, it searches the web without asking. When a study-guide build has questions the book does not answer, it does the same. Then it:

- adds up to 3 of the pages it found to the collection, marked "added automatically" in `collection.json`;
- answers again from those pages only, word for word, with the page address and fetch date, labelled "web page, not the book";
- keeps the model's web summary (marked NOT VERIFIED) when no added page states the answer.

A whole study-guide build is one change, and so is one tutor search, so one `undo` removes every page it added. To turn the automatic search off everywhere:

```
export RAG_AUTO_WEB=0
```

With it off, the tutor asks "Search the web for it? (y/N)" and adds no pages. `answer.py` and the Open WebUI chat still ask before searching the web either way.

**Undo and history.** Nothing is ever deleted:

- Every change is one line in `collections/<name>/.library-history.jsonl`.
- A file's earlier copy is kept in `collections/<name>/.history/` before it is overwritten.
- Undone or removed sources are moved to `removed/<collection>/`.
- Pages imported before this history existed are not in it. Use `remove` for those.
- The old `web/.imports.jsonl` history (from the first web-import version) is no longer read.

**Where pages go.** Each page is saved as `collections/<name>/web/<site>-<path>.md`. Its address and fetch date are kept in a header, so answers cite them like this:

```
Source: example.edu-notes-zener.md (https://example.edu/notes/zener.html, fetched 2026-12-06)
```

**Safety rules (in `src/webimport.py`):**

- It obeys robots.txt. If robots.txt can't be read, nothing is fetched from that site.
- It makes at most one request every 2 seconds per site.
- It refuses local and private addresses.
- It uses only the plain HTTP fetcher: no browser, no stealth mode, no Cloudflare solving.
- It saves only the main text. Hidden text and scripts are removed.
- Menus, navigation boxes and lists of links are left out. Links are kept as plain words; the page address is in the header.
- Pages that need JavaScript are not saved. The app says so.

**Through MCP.** The MCP server gets an `add_web_page` tool only when it is started with `RAG_MCP_WEB=1`.

## Logs

- Skill runs, installs and new skills are logged to `logs/skills.jsonl`, with tokens for model-run skills.
- Questions asked inside a skill are traced as usual in `logs/traces.jsonl`.

## Tests (offline)

```
python tests/test_skills.py
python tests/test_webimport.py
python tests/test_tutor.py
python tests/test_study.py
```
