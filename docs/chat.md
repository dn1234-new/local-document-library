# Chat server (step 8b / item 2)

`src/server.py` speaks the OpenAI chat API on http://127.0.0.1:8000/v1 (model id: document-search).
Built on Starlette, which was installed with the `mcp` package, so there is nothing new to pip install.

## Check it (Ollama running)
    python tests/test_server_parity.py data      # real HTTP vs direct answers; must say PASS

## Run it
    python src/server.py
Optional: RAG_PORT=8001, RAG_DATA_DIR=/other/folder, RAG_API_KEY=secret (clients must then send it).

## Connect Open WebUI
In Open WebUI: Admin Settings > Connections > OpenAI > Add Connection. API URL http://localhost:8000/v1
(if Open WebUI runs in Docker on the same Mac, use http://host.docker.internal:8000/v1), API key blank
(or your RAG_API_KEY; scripts/start.sh makes one per install in .install/api_key). Save, then pick "document-search" as the model in a new chat.
(Steps from docs.openwebui.com, "starting with openai compatible".)

## How the chat behaves
- Answer: a short answer in plain words, then "Evidence": the passages it cites, word for word, with file and page, plus other close passages. A table row is quoted as is. With `RAG_ANSWER_MODE=quote` the answer is the single best passage word for word.
- "I need one detail": answer the clarifying question in your next message.
- Not found: reply "search online" to try the web (marked not verified).
- Open WebUI's background requests (chat titles, tags) start with "### Task:" and are answered without a search.
Every call is logged with its tokens in logs/server_calls.jsonl.
