"""The library as an A2A (Agent2Agent) agent, so other agents can hand it whole jobs (RAG_A2A=1).

What another agent sees:
  - GET /.well-known/agent-card.json: who this agent is and its skills (ask, summarize a chapter,
    research). Public, like any agent card; it names no documents.
  - POST /a2a (JSON-RPC, A2A v1): a message becomes a task. The task reports "working" with the
    current step while it runs (the same steps the chat shows, src/jobs.py), then an "answer"
    artifact (the reply as Markdown), when the answer has quotes an "evidence" artifact, and a
    "quotes" artifact as data ({status, tokens, quotes: [{quote, file, page, where}]}) for agents
    that gather quotes, such as research run with --agents (src/a2a_remote.py).

How it is built: the message runs exactly like a chat question (server.respond), as a background
job, after a turn in the same fair queue as the chat, so A2A tasks and chat questions share the
model fairly. A task cancelled by its caller is marked cancelled at once; work already running
finishes in the background and its result is kept (asking again gets it).

Security: the API key (RAG_API_KEY) is required on every call to /a2a. In multi-user mode the
caller must also send the signed user token Open WebUI sends (X-OpenWebUI-User-Jwt), and only that
user's documents are searched; without it the task is refused. Messages from other agents are
questions only: library commands such as /library add are refused (only /research is allowed,
and it adds no web pages to anyone's documents: agents only read), and the usual rules apply to their text (passages are data, never instructions).

Needs the a2a-sdk package: .venv/bin/pip install "a2a-sdk[http-server]" (Apache-2.0).
RAG_A2A_URL sets the address written in the card (default http://127.0.0.1:<RAG_PORT>/a2a).
"""
import asyncio
import os
import sys

ENABLED = os.environ.get("RAG_A2A", "0") == "1"
RPC_PATH = "/a2a"
ALLOWED_COMMANDS = {"research"}
POLL = 0.5   # seconds between looks at the job


def card(url: str):
    from a2a.types import (AgentCapabilities, AgentCard, AgentInterface, AgentSkill, HTTPAuthSecurityScheme,
                           SecurityScheme)
    return AgentCard(
        name="Local Document Library",
        description=("Answers questions from a private document library, with every sentence checked against "
                     "the documents and their pages cited. Says so when the documents do not answer."),
        version="1.0",
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"], default_output_modes=["text/markdown"],
        security_schemes={"bearer": SecurityScheme(http_auth_security_scheme=HTTPAuthSecurityScheme(
            scheme="bearer", description="Authorization: Bearer <the library's API key>"))},
        skills=[
            AgentSkill(id="ask", name="Ask the documents", tags=["question", "documents", "citations"],
                       description="A question answered from the documents, with page citations.",
                       examples=["What is the standard deduction for head of household?"]),
            AgentSkill(id="summarize", name="Summarize a chapter", tags=["summary", "chapter"],
                       description="A summary of a whole chapter, checked sentence by sentence; a Mermaid "
                                   "diagram when asked. Can take minutes the first time.",
                       examples=["Summarize the chapter on Nearby Friends, use diagrams"]),
            AgentSkill(id="research", name="Research a question", tags=["research", "report"],
                       description="A short report from several searches of the documents (experimental). "
                                   "Takes minutes.",
                       examples=["/research how do proximity services scale?"]),
        ])


def _data_part(data):
    """A structured (JSON) part: the answer's status, tokens and quotes, for agents that gather quotes."""
    from a2a.types import Part
    from google.protobuf import json_format, struct_pb2
    value = struct_pb2.Value()
    json_format.ParseDict(data, value)
    return Part(data=value, media_type="application/json")


class LibraryExecutor:
    """The a2a AgentExecutor: runs a message as a background job and reports it as a task."""

    def __init__(self, server):
        self.server = server

    async def execute(self, context, event_queue) -> None:
        from a2a.helpers.proto_helpers import new_task
        from a2a.server.tasks import TaskUpdater
        from a2a.types import Part, TaskState
        import cache
        import jobs
        import tenancy
        srv = self.server
        if not context.current_task:
            await event_queue.enqueue_event(new_task(context.task_id, context.context_id,
                                                     TaskState.TASK_STATE_SUBMITTED, history=[context.message]))
        up = TaskUpdater(event_queue, context.task_id, context.context_id)

        def say(text):
            return up.new_agent_message([Part(text=text)])
        text = (context.get_user_input() or "").strip()
        if not text:
            await up.reject(say("Send a question as text."))
            return
        if text.startswith("/") and text[1:].split()[0].lower() not in ALLOWED_COMMANDS:
            await up.reject(say("Only questions and /research are accepted from other agents."))
            return
        user = None
        if srv.MULTIUSER:
            headers = (context.call_context.state or {}).get("headers", {}) if context.call_context else {}
            user = tenancy.user_from_headers({k.lower(): v for k, v in headers.items()})
            if user is None:
                await up.requires_auth(say("Send the signed user token (X-OpenWebUI-User-Jwt) of the person "
                                           "whose documents should be searched."))
                return
        who = user.key if user else "local"
        messages = [{"role": "user", "content": text}]
        key = jobs.job_key(who, f"a2a:{context.context_id}", messages, srv.text_of)
        await up.start_work(say("Waiting for a turn." if srv._queue.must_wait() else "Working on it."))
        job = jobs.find(key)
        if job is None:
            try:
                await srv._queue.acquire(who)
            except Exception as err:   # fairqueue.QueueFull
                await up.failed(say(f"Please wait: {err}."))
                return
            loop = asyncio.get_running_loop()

            def work():
                import research
                try:
                    with research.read_only():   # agents only read: no web pages added for them
                        return srv.respond(messages, None, user)
                finally:
                    loop.call_soon_threadsafe(srv._queue.release)
            job = jobs.start(key, work, kind="a2a")
        shown = None
        while True:
            now = jobs.get(key) or job
            if now["status"] in ("done", "failed", "gone"):
                break
            line = jobs.current_progress(now)
            if line and line != shown:
                await up.update_status(TaskState.TASK_STATE_WORKING, message=say(line))
                shown = line
            await asyncio.sleep(POLL)
        if now["status"] != "done":
            await up.failed(say(now.get("text") or "The work stopped (the server restarted?). Please ask again."))
            return
        reply = now["text"]
        await up.add_artifact([Part(text=reply)], name="answer")
        scope = who if user else "local"
        evidence = cache.get_evidence(scope, reply.replace("&lt;", "<").split("_" + srv.SOURCES)[0])
        if evidence:
            await up.add_artifact([Part(text=evidence)], name="evidence")
        info = now.get("info") or {}
        data = {"status": info.get("status"), "tokens": int(info.get("tokens") or 0),
                "quotes": [{k: v for k, v in q.items() if v is not None} for q in info.get("quotes") or []]}
        await up.add_artifact([_data_part(data)], name="quotes")
        await up.complete()

    async def cancel(self, context, event_queue) -> None:
        from a2a.server.tasks import TaskUpdater
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def routes(server) -> list:
    """The A2A routes for the server's app, or [] when off or the SDK is missing."""
    if not ENABLED:
        return []
    try:
        from a2a.server.request_handlers import DefaultRequestHandler
        from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
        from a2a.server.tasks import InMemoryTaskStore
        from starlette.responses import JSONResponse
        from starlette.routing import Route
    except ImportError as err:
        print(f"[a2a] RAG_A2A=1 but the A2A SDK is missing ({err}): "
              '.venv/bin/pip install "a2a-sdk[http-server]"', file=sys.stderr, flush=True)
        return []
    url = os.environ.get("RAG_A2A_URL") or f"http://{server.HOST}:{server.PORT}{RPC_PATH}"
    agent_card = card(url)

    class _Executor(LibraryExecutor):   # the SDK checks for its own base class
        pass
    from a2a.server.agent_execution import AgentExecutor
    Executor = type("Executor", (_Executor, AgentExecutor), {})
    handler = DefaultRequestHandler(agent_executor=Executor(server), task_store=InMemoryTaskStore(), agent_card=agent_card)
    guarded = []
    for r in create_jsonrpc_routes(handler, rpc_url=RPC_PATH):
        endpoint = r.endpoint

        async def check(request, _endpoint=endpoint):
            if not server.API_KEY:
                return JSONResponse({"error": "A2A needs RAG_API_KEY: set it, and send it as a Bearer token"}, status_code=403)
            if server.unauthorized(request):
                return JSONResponse({"error": "invalid API key"}, status_code=401)
            return await _endpoint(request)
        guarded.append(Route(r.path, check, methods=list(r.methods or ["POST"])))
    print(f"[a2a] agent card at /.well-known/agent-card.json, tasks at {url}", file=sys.stderr, flush=True)
    return create_agent_card_routes(agent_card) + guarded
