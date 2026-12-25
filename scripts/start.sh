#!/usr/bin/env bash
# Start the document chat: our server (http://127.0.0.1:8000/v1) and Open WebUI
# (http://127.0.0.1:8080), then open the browser. Ctrl+C stops both.
#   RAG_PORT=8001 WEBUI_PORT=8081 scripts/start.sh   other ports
#   scripts/start.sh --no-webui                      server only (for MCP or another client)
#   RAG_MULTIUSER=1 scripts/start.sh                 several users (src/tenancy.py)
#   RAG_MULTIUSER=1 RAG_INSTANCES=2 RAG_VALKEY_URL=valkey://localhost:6379/0 scripts/start.sh
#        two document servers behind nginx on RAG_PORT, plus the indexing worker (needs nginx and Valkey)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STATE="$ROOT/.install"
RAG_PORT="${RAG_PORT:-8000}"
WEBUI_PORT="${WEBUI_PORT:-8080}"
WITH_WEBUI=1
[ "${1:-}" = "--no-webui" ] && WITH_WEBUI=0
[ -x .webui/bin/open-webui ] || WITH_WEBUI=0

fail() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }
[ -f "$STATE/installed" ] || fail "not installed yet. Run scripts/install.sh first."
curl -sf http://127.0.0.1:11434/api/version >/dev/null || fail "Ollama is not running. Start it and try again."

port_busy() { .venv/bin/python -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1', $1)) == 0 else 1)"; }
port_busy "$RAG_PORT" && fail "port $RAG_PORT is in use (another server running?). Stop it, or set RAG_PORT."
[ "$WITH_WEBUI" = 1 ] && port_busy "$WEBUI_PORT" && fail "port $WEBUI_PORT is in use (another Open WebUI running?). Stop it, or set WEBUI_PORT."

PIDS=()
stop() {
  trap - INT TERM EXIT
  echo
  echo "Stopping..."
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
  rm -f "$STATE/pids"
  echo "Stopped."
}
trap stop INT TERM EXIT

wait_for() {  # url, seconds, name, log
  for _ in $(seq 1 "$2"); do curl -sf "$1" >/dev/null && return 0; sleep 1; done
  echo "$3 did not start in $2 seconds. Last lines of $4:"; tail -20 "$4"; exit 1
}

# A key for this install, so only Open WebUI (which gets it below) can use the document server.
if [ ! -s "$STATE/api_key" ]; then
  (umask 077; .venv/bin/python -c "import secrets; print(secrets.token_urlsafe(32))" > "$STATE/api_key")
fi
chmod 600 "$STATE/api_key"
export RAG_API_KEY="$(cat "$STATE/api_key")"

# Multi-user: Open WebUI signs who is asking with this secret, and the server checks the signature.
if [ "${RAG_MULTIUSER:-0}" = 1 ]; then
  if [ ! -s "$STATE/user_jwt_secret" ]; then
    (umask 077; .venv/bin/python -c "import secrets; print(secrets.token_urlsafe(48))" > "$STATE/user_jwt_secret")
  fi
  chmod 600 "$STATE/user_jwt_secret"
  export RAG_USER_JWT_SECRET="$(cat "$STATE/user_jwt_secret")"
fi
INSTANCES="${RAG_INSTANCES:-1}"
if [ "$INSTANCES" -gt 1 ]; then
  [ "${RAG_MULTIUSER:-0}" = 1 ] || fail "RAG_INSTANCES needs RAG_MULTIUSER=1."
  [ -n "${RAG_VALKEY_URL:-}" ] || fail "RAG_INSTANCES needs Valkey (shared limits, cache and index jobs): brew install valkey, start it (brew services start valkey), and set RAG_VALKEY_URL=valkey://localhost:6379/0."
  .venv/bin/python -c "import valkey, os; valkey.Valkey.from_url(os.environ['RAG_VALKEY_URL']).ping()" 2>/dev/null \
    || fail "Valkey is not reachable at $RAG_VALKEY_URL (is it running? is the valkey package installed: .install/bin/uv pip install --python .venv/bin/python valkey?)."
  command -v nginx >/dev/null || fail "RAG_INSTANCES needs nginx to share questions between the servers: brew install nginx."
  for i in $(seq 1 "$INSTANCES"); do port_busy $((RAG_PORT + i)) && fail "port $((RAG_PORT + i)) is in use."; done
fi

# Wait for the document server while it reads and indexes, showing its progress lines here.
# No time limit while it is running and still printing progress; it stops waiting only if the
# server exits, or prints nothing new for STALL_MINUTES.
STALL_MINUTES="${STALL_MINUTES:-20}"
PROGRESS='^(Reading|Embedding|  (Embedding|Reading)|Warning|Removed|\[watcher\])'
wait_for_server() {  # pid, log
  local shown=0 total idle=0
  while :; do
    local ready=0
    curl -sf "http://127.0.0.1:$RAG_PORT/" >/dev/null && ready=1
    total=$(wc -l < "$2" | tr -d ' ')
    if [ "$total" -gt "$shown" ]; then
      sed -n "$((shown + 1)),${total}p" "$2" | grep -E "$PROGRESS" || true
      shown=$total; idle=0
    fi
    [ "$ready" = 1 ] && return 0
    kill -0 "$1" 2>/dev/null || { echo "The document server stopped. Last lines of $2:"; tail -20 "$2"; exit 1; }
    if [ "$total" -le "$shown" ]; then
      idle=$((idle + 1))
      if [ "$idle" -ge $((STALL_MINUTES * 60)) ]; then
        echo "The document server printed nothing for $STALL_MINUTES minutes. Last lines of $2:"; tail -20 "$2"; exit 1
      fi
    fi
    sleep 1
  done
}

if [ "$INSTANCES" -le 1 ]; then
  echo "Starting the document server on port $RAG_PORT (new or changed documents are read and indexed first)..."
  RAG_PORT="$RAG_PORT" .venv/bin/python src/server.py > "$STATE/server.log" 2>&1 &
  PIDS+=($!)
  echo "$!" > "$STATE/pids"
  SERVER_PID=$!
  wait_for_server "$SERVER_PID" "$STATE/server.log"
else
  # Several document servers on RAG_PORT+1.., nginx on RAG_PORT sending each question to the least busy
  # one, and the indexing worker reading uploads in the background (src/indexer.py).
  : > "$STATE/pids"
  UPSTREAMS=""
  for i in $(seq 1 "$INSTANCES"); do
    port=$((RAG_PORT + i))
    echo "Starting document server $i of $INSTANCES on port $port..."
    RAG_PORT="$port" .venv/bin/python src/server.py > "$STATE/server-$i.log" 2>&1 &
    PIDS+=($!); echo "$!" >> "$STATE/pids"
    [ "$i" = 1 ] && SERVER_PID=$!
    UPSTREAMS="$UPSTREAMS    server 127.0.0.1:$port;
"
    RAG_PORT="$port" wait_for_server "$!" "$STATE/server-$i.log"
  done
  ln -sf "server-1.log" "$STATE/server.log"
  echo "Starting the indexing worker..."
  .venv/bin/python src/indexer.py > "$STATE/indexer.log" 2>&1 &
  PIDS+=($!); echo "$!" >> "$STATE/pids"
  mkdir -p "$STATE/nginx"
  cat > "$STATE/nginx/nginx.conf" <<NGINX
# Made by scripts/start.sh for RAG_INSTANCES=$INSTANCES (local only; see deploy/nginx.conf.example for HTTPS).
daemon off;
worker_processes 1;
pid $STATE/nginx/nginx.pid;
error_log $STATE/nginx/error.log warn;
events { worker_connections 256; }
http {
  access_log off;
  client_body_temp_path $STATE/nginx/body;
  proxy_temp_path $STATE/nginx/proxy;
  fastcgi_temp_path $STATE/nginx/fastcgi;
  uwsgi_temp_path $STATE/nginx/uwsgi;
  scgi_temp_path $STATE/nginx/scgi;
  client_max_body_size 80m;
  upstream document_servers {
    least_conn;   # answers take seconds: send each question to the server with the fewest in progress
$UPSTREAMS  }
  server {
    listen 127.0.0.1:$RAG_PORT;
    location / {
      proxy_pass http://document_servers;
      proxy_set_header Host 127.0.0.1;   # the servers answer only requests addressed to this computer
      proxy_http_version 1.1;
      proxy_set_header Connection "";
      proxy_buffering off;               # streamed replies pass straight through
      proxy_read_timeout 900s;           # research runs take minutes
    }
  }
}
NGINX
  nginx -t -c "$STATE/nginx/nginx.conf" -p "$STATE/nginx" 2>"$STATE/nginx/test.log" \
    || { cat "$STATE/nginx/test.log"; fail "the generated nginx configuration did not pass nginx -t."; }
  nginx -c "$STATE/nginx/nginx.conf" -p "$STATE/nginx" > "$STATE/nginx/nginx.log" 2>&1 &
  PIDS+=($!); echo "$!" >> "$STATE/pids"
  wait_for "http://127.0.0.1:$RAG_PORT/" 30 "nginx" "$STATE/nginx/error.log"
  echo "nginx on port $RAG_PORT shares questions between $INSTANCES document servers."
fi

# After start: documents added while running are read at the next question; show that here too.
follow_log() {  # pid, log
  local shown total
  shown=$(wc -l < "$2" | tr -d ' ')
  while kill -0 "$1" 2>/dev/null; do
    total=$(wc -l < "$2" | tr -d ' ')
    if [ "$total" -gt "$shown" ]; then
      sed -n "$((shown + 1)),${total}p" "$2" | grep -E "$PROGRESS" || true
      shown=$total
    fi
    sleep 1
  done
}

URL="http://127.0.0.1:$RAG_PORT/v1"
if [ "$WITH_WEBUI" = 1 ]; then
  echo "Starting Open WebUI on port $WEBUI_PORT..."
  .webui/bin/python -I scripts/webui_admin.py "$ROOT/.webui-data" "$STATE" || fail "could not set up the Open WebUI sign-in."
  LOGIN_EMAIL="$(sed -n 's/^email: //p' "$STATE/webui-login.txt")"
  LOGIN_PASSWORD="$(sed -n 's/^password: //p' "$STATE/webui-login.txt")"
  (
    cd .webui-data
    export DATA_DIR="$ROOT/.webui-data"
    export WEBUI_ADMIN_EMAIL="$LOGIN_EMAIL" WEBUI_ADMIN_PASSWORD="$LOGIN_PASSWORD" WEBUI_ADMIN_NAME="Admin"
    export ENABLE_SIGNUP=False                    # nobody else can make an account
    # Multi-user mode (src/tenancy.py): Open WebUI tells the document server who is asking.
    # Add people in Open WebUI's Admin Panel > Users (sign-up stays off).
    # Open WebUI shows a model only to admins until it is shared; here every signed-in user may use it.
    # Attached files go to our server (scripts/openwebui_upload_filter.py), so Open WebUI does not embed them.
    if [ "${RAG_MULTIUSER:-0}" = 1 ]; then
      export ENABLE_FORWARD_USER_INFO_HEADERS=True BYPASS_MODEL_ACCESS_CONTROL=True BYPASS_EMBEDDING_AND_RETRIEVAL=True
      export FORWARD_USER_INFO_HEADER_JWT_SECRET="$RAG_USER_JWT_SECRET"   # signed user identity (src/tenancy.py)
      # A file goes to our server the moment it is attached (PUT /v1/library/process), so Open WebUI
      # never reads it itself: that took minutes for a big PDF.
      export CONTENT_EXTRACTION_ENGINE=external EXTERNAL_DOCUMENT_LOADER_URL="http://127.0.0.1:$RAG_PORT/v1/library"
      export EXTERNAL_DOCUMENT_LOADER_API_KEY="$RAG_API_KEY"
    fi
    export CORS_ALLOW_ORIGIN="http://127.0.0.1:$WEBUI_PORT;http://localhost:$WEBUI_PORT"
    export ENABLE_PERSISTENT_CONFIG=False         # these settings apply on every start
    export ENABLE_OLLAMA_API=False                # show only the document models
    export OPENAI_API_BASE_URLS="http://127.0.0.1:$RAG_PORT/v1"
    export OPENAI_API_KEYS="$RAG_API_KEY"
    export DEFAULT_MODELS="document-search"
    export ENABLE_TAGS_GENERATION=False ENABLE_FOLLOW_UP_GENERATION=False
    export DEFAULT_PROMPT_SUGGESTIONS='[]'          # no generic "ideas for kids' art" prompts
    export WEBUI_NAME="Local Document Library"
    export OFFLINE_MODE=True                      # no model downloads or update checks
    export ANONYMIZED_TELEMETRY=False SCARF_NO_ANALYTICS=true DO_NOT_TRACK=true
    exec "$ROOT/.webui/bin/open-webui" serve --host 127.0.0.1 --port "$WEBUI_PORT"
  ) > "$STATE/webui.log" 2>&1 &
  PIDS+=($!)
  echo "$!" >> "$STATE/pids"
  wait_for "http://127.0.0.1:$WEBUI_PORT/health" 300 "Open WebUI" "$STATE/webui.log"
  if [ "${RAG_MULTIUSER:-0}" = 1 ]; then   # uploads from the chat; deleted users' documents (multi-user mode)
    .webui/bin/python -I scripts/webui_functions.py "http://127.0.0.1:$WEBUI_PORT" "$STATE" "http://127.0.0.1:$RAG_PORT/v1" \
      || echo "Warning: the Open WebUI functions could not be installed; attached files will not be added and deleted users' documents not removed."
  fi
  URL="http://127.0.0.1:$WEBUI_PORT"
  if [ "$(uname -s)" = Darwin ]; then open "$URL"; elif command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1 || true; fi
fi

echo
echo "Ready: $URL"
if [ "$WITH_WEBUI" = 1 ]; then
  echo "Sign in as $LOGIN_EMAIL. The password is in .install/webui-login.txt (only you can read it)."
fi
echo "Logs: .install/server.log, .install/webui.log. Press Ctrl+C to stop."
follow_log "$SERVER_PID" "$STATE/server.log" &
PIDS+=($!)
wait
