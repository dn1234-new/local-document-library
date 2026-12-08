# MCP server (step 8)

Exposes the document search as two read-only tools: `search_documents(question, detail="")` and `list_documents()`.

## Install (once, in the project's venv)
    pip install "mcp"

## Check it works (Ollama running)
    python tests/test_mcp_parity.py data              # 28 reviewed questions through real MCP vs direct; must say PASS
    python tests/test_mcp_parity.py data 0 tests/questions.json   # the 70 questions

## Connect a client
Claude Desktop / Claude Code style config (use your own absolute paths):

    {"mcpServers": {"document-search": {
        "command": "/path/to/local-document-library/.venv/bin/python",
        "args": ["/path/to/local-document-library/src/mcp_server.py"]}}}

Optional: `"env": {"RAG_DATA_DIR": "/path/to/other/folder"}` to point at another folder (fixed at start; the caller cannot change it).

## Safety
Read-only, no web tool, fixed folder, results labelled as untrusted quotes. Every call is logged with its tokens in `logs/mcp_calls.jsonl`.
