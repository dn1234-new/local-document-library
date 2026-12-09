#!/usr/bin/env bash
# Local Document Library: one-command install for macOS and Linux.
#
#   scripts/install.sh              everything (app, Open WebUI, models, sample document)
#   scripts/install.sh --no-webui   skip Open WebUI (terminal, MCP and chat server only)
#   scripts/install.sh --no-ollama-install   stop with a link instead of installing Ollama
#
# Safe to run again: finished steps are skipped. Everything it creates stays inside this
# folder (Python, packages, Open WebUI and its data), except Ollama and its models, so
# scripts/uninstall.sh can remove it all (Ollama only with --all, and only if this script
# installed it). It never changes your shell profile or PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STATE="$ROOT/.install"
MANIFEST="$STATE/manifest"
PYTHON_VERSION="3.12"
WEBUI_VERSION="0.13.5"
UV_VERSION="0.11.32"
WITH_WEBUI=1
WITH_MODELS=1
WITH_CHECK=1
INSTALL_OLLAMA=1
for arg in "$@"; do
  case "$arg" in
    --no-webui) WITH_WEBUI=0 ;;
    --no-models) WITH_MODELS=0 ;;
    --no-check) WITH_CHECK=0 ;;
    --no-ollama-install) INSTALL_OLLAMA=0 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg"; exit 2 ;;
  esac
done

say() { printf '\n==> %s\n' "$*"; }
note() { printf '    %s\n' "$*"; }
fail() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }
record() { grep -qxF "$1" "$MANIFEST" 2>/dev/null || echo "$1" >> "$MANIFEST"; }

mkdir -p "$STATE"
touch "$MANIFEST"

# uv keeps its Python downloads, cache and tools inside this folder.
export UV_PYTHON_INSTALL_DIR="$STATE/python"
export UV_CACHE_DIR="$STATE/cache"
export UV_NO_MODIFY_PATH=1

say "Checking this computer"
OS="$(uname -s)"
case "$OS" in
  Darwin|Linux) note "System: $OS $(uname -m)" ;;
  *) fail "only macOS and Linux are supported (found $OS)." ;;
esac
if [ "$OS" = Darwin ]; then MEM_BYTES="$(sysctl -n hw.memsize)"; else MEM_BYTES="$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) * 1024 ))"; fi
MEM_GB=$(( MEM_BYTES / 1024 / 1024 / 1024 ))
note "Memory: ${MEM_GB} GB"
if [ "$MEM_GB" -lt 16 ]; then
  note "Warning: the default models need about 13 GB while running; with less than 16 GB this may be slow or fail."
fi
command -v curl >/dev/null || fail "curl is needed. Install it and run this again."

say "Checking Ollama"
ollama_up() { curl -sf http://127.0.0.1:11434/api/version >/dev/null; }
wait_ollama() { for _ in $(seq 1 "$1"); do ollama_up && return 0; sleep 1; done; return 1; }
find_ollama() {
  if command -v ollama >/dev/null; then command -v ollama; return; fi
  for app in /Applications/Ollama.app "$HOME/Applications/Ollama.app"; do
    [ -x "$app/Contents/Resources/ollama" ] && { echo "$app/Contents/Resources/ollama"; return; }
  done
}
OLLAMA="$(find_ollama || true)"
if [ -z "$OLLAMA" ]; then
  [ "$INSTALL_OLLAMA" = 1 ] || fail "Ollama is not installed. Get it from https://ollama.com/download, start it, then run this again."
  if [ "$OS" = Darwin ]; then
    MAC_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"
    [ "$MAC_MAJOR" -ge 14 ] || fail "Ollama needs macOS 14 (Sonoma) or newer; this Mac has $(sw_vers -productVersion)."
    if command -v brew >/dev/null; then
      note "Installing the Ollama app with Homebrew (brew install --cask ollama-app)..."
      brew install --cask ollama-app
      record "ollama brew-cask ollama-app"
    else
      APPDIR=/Applications
      [ -w "$APPDIR" ] || { APPDIR="$HOME/Applications"; mkdir -p "$APPDIR"; }
      note "Downloading the Ollama app from its official GitHub releases into $APPDIR ..."
      curl -fL --progress-bar -o "$STATE/Ollama-darwin.zip" https://github.com/ollama/ollama/releases/latest/download/Ollama-darwin.zip
      ditto -x -k "$STATE/Ollama-darwin.zip" "$APPDIR"
      rm -f "$STATE/Ollama-darwin.zip"
      record "ollama app $APPDIR/Ollama.app"
    fi
    note "If the Ollama app asks to install its command line tool, you can say yes or no; this app works either way."
  else
    note "Installing Ollama with its official script (https://ollama.com/install.sh)."
    note "It installs into /usr and sets up a background service, so it will ask for your password."
    curl -fsSL https://ollama.com/install.sh | sh
    record "ollama linux-script"
  fi
  OLLAMA="$(find_ollama || true)"
  [ -n "$OLLAMA" ] || fail "Ollama was installed but its program was not found. Open a new terminal and run this again."
fi
note "Ollama: $OLLAMA"
if ! ollama_up; then
  if [ "$OS" = Darwin ]; then
    note "Starting the Ollama app..."
    open -a Ollama 2>/dev/null || open "$(dirname "$(dirname "$(dirname "$OLLAMA")")")" 2>/dev/null || true
    wait_ollama 60 || true
  fi
  ollama_up || fail "Ollama is installed but not running. Start it (the Ollama app, or 'ollama serve') and run this again."
fi
note "Ollama is running."
echo "$OLLAMA" > "$STATE/ollama_path"

say "Getting uv (Python installer)"
if command -v uv >/dev/null; then
  UV="$(command -v uv)"
  note "Using your uv: $UV"
elif [ -x "$STATE/bin/uv" ]; then
  UV="$STATE/bin/uv"
  note "Using uv installed earlier: $UV"
else
  note "Downloading uv $UV_VERSION into $STATE/bin (your PATH and shell profile are not changed)."
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$STATE/bin" UV_NO_MODIFY_PATH=1 sh >/dev/null
  UV="$STATE/bin/uv"
  [ -x "$UV" ] || fail "uv could not be installed."
fi

say "Setting up the app (Python $PYTHON_VERSION in .venv)"
if [ ! -x .venv/bin/python ]; then
  "$UV" venv --quiet --python "$PYTHON_VERSION" .venv
  record "dir .venv"
else
  note ".venv already exists."
fi
"$UV" pip install --quiet --python .venv/bin/python -e ".[all]"
note "App packages are installed."

if [ "$WITH_WEBUI" = 1 ]; then
  say "Setting up Open WebUI $WEBUI_VERSION (in .webui, data in .webui-data)"
  if [ ! -x .webui/bin/python ]; then
    "$UV" venv --quiet --python "$PYTHON_VERSION" .webui
    record "dir .webui"
  fi
  if [ "$(.webui/bin/python -c 'import importlib.metadata as m; print(m.version("open-webui"))' 2>/dev/null || true)" != "$WEBUI_VERSION" ]; then
    note "Installing (first time takes a few minutes)..."
    "$UV" pip install --quiet --python .webui/bin/python "open-webui==$WEBUI_VERSION"
  else
    note "Open WebUI $WEBUI_VERSION is already installed."
  fi
  if [ ! -d .webui-data ]; then mkdir .webui-data; record "dir .webui-data"; fi
fi

if [ "$WITH_MODELS" = 1 ]; then
  say "Getting the models"
  for model in $(sed -nE 's/^(EMBED_MODEL|CHAT_MODEL|SMALL_MODEL|GRADE_MODEL) = "([^"]*)".*/\2/p' src/config.py); do
    if "$OLLAMA" list | awk 'NR > 1 {print $1}' | grep -qxF "$model"; then
      note "$model is already downloaded."
    else
      note "Downloading $model ..."
      "$OLLAMA" pull "$model"
    fi
  done
fi

say "Checking for documents"
if ls data 2>/dev/null | grep -qiE '\.(pdf|txt|md|docx)$' || [ -d collections ]; then
  note "Your documents are in place; nothing added."
else
  mkdir -p data
  cp tests/public/p501.pdf data/sample-irs-p501.pdf
  record "sample data/sample-irs-p501.pdf $(cksum < data/sample-irs-p501.pdf | awk '{print $1}')"
  note "Added a sample document (IRS Publication 501) to data/ so you can try it right away."
  note "Put your own PDFs in data/ (and delete the sample whenever you like)."
fi

if [ "$WITH_CHECK" = 1 ] && [ "$WITH_MODELS" = 1 ] && [ -f data/sample-irs-p501.pdf ]; then
  say "Trying one question (the first run reads and indexes the document)"
  if ! RAG_AUTO_WEB=0 .venv/bin/python src/answer.py data "What is the standard deduction for married filing separately?" </dev/null; then
    note "Warning: the test question did not finish (see above). The install is done; try scripts/start.sh."
  fi
fi

date > "$STATE/installed"
say "Installed."
note "Start it:      scripts/start.sh   (opens the chat in your browser)"
note "Terminal only: .venv/bin/python src/answer.py data \"your question\""
note "Remove it:     scripts/uninstall.sh"
