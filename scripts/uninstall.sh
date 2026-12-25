#!/usr/bin/env bash
# Remove what scripts/install.sh created, all inside this folder: .venv, Open WebUI's
# software, the search index, logs and pip's download cache. It first shows what it will remove
# and keep, and asks before deleting anything.
#   scripts/uninstall.sh         keep your documents, your Open WebUI chat history and
#                                the Ollama models (other apps may use them)
#   scripts/uninstall.sh --all   complete removal: also the chat history, the Ollama
#                                models this app uses, and Ollama itself if
#                                scripts/install.sh installed it
#   add --yes to skip the question (for scripts)
# Your documents (data/, collections/) are always kept. The sample document is removed
# only if you have not changed it. Safe to run again.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STATE="$ROOT/.install"
MANIFEST="$STATE/manifest"
ALL=0
YES=0
for arg in "$@"; do
  case "$arg" in
    --all) ALL=1 ;;
    --yes|-y) YES=1 ;;
    *) echo "Unknown option: $arg"; echo "Usage: scripts/uninstall.sh [--all] [--yes]"; exit 2 ;;
  esac
done

CHATS=.webui-data
OLLAMA="$(command -v ollama || cat "$STATE/ollama_path" 2>/dev/null || true)"
MODELS="$(sed -nE 's/^(EMBED_MODEL|CHAT_MODEL|GRADE_MODEL) = "([^"]*)".*/\2/p' src/config.py | tr '\n' ' ')"
OLLAMA_HOW=""
[ -f "$MANIFEST" ] && OLLAMA_HOW="$(awk '$1 == "ollama" {print $2; exit}' "$MANIFEST")"

# What would go, before touching anything.
plan=()
add() { [ -e "$1" ] && plan+=("$1"); }
if [ -f "$MANIFEST" ]; then
  while read -r kind a b; do
    case "$kind" in
      dir) [ "$a" = "$CHATS" ] || add "$a" ;;
      sample)
        if [ -f "$a" ] && [ "$(cksum < "$a" | awk '{print $1}')" = "$b" ]; then add "$a"; fi ;;
    esac
  done < "$MANIFEST"
fi
add index_store
add logs
add tests/experiment_cache
add .install
[ "$ALL" = 1 ] && [ -e "$CHATS" ] && plan+=("$CHATS (Open WebUI chat history and sign-in)")
if [ "$ALL" = 1 ] && [ -n "$OLLAMA" ]; then
  for model in $MODELS; do plan+=("Ollama model $model"); done
fi
[ "$ALL" = 1 ] && [ -n "$OLLAMA_HOW" ] && plan+=("Ollama itself (scripts/install.sh installed it)")

if [ ${#plan[@]} -eq 0 ]; then
  echo "Nothing to remove; it is already uninstalled."
  [ "$ALL" = 0 ] && [ -e "$CHATS" ] && echo "Your chat history is still in $CHATS/ (remove it with: scripts/uninstall.sh --all)."
  exit 0
fi

echo "This will remove:"
printf '  %s\n' "${plan[@]}"
echo "It will keep:"
[ -d data ] && echo "  your documents in data/"
[ -d collections ] && echo "  your documents in collections/"
[ -d research ] && echo "  your research reports in research/"
if [ "$ALL" = 0 ]; then
  [ -e "$CHATS" ] && echo "  your Open WebUI chat history in $CHATS/"
  [ -n "$OLLAMA" ] && echo "  Ollama and its models ($MODELS)"
  echo "For a complete removal, including chat history and models, run: scripts/uninstall.sh --all"
else
  [ -n "$OLLAMA" ] && [ -z "$OLLAMA_HOW" ] && echo "  Ollama itself (it was installed before this app)"
fi

if [ "$YES" = 0 ]; then
  if [ ! -t 0 ]; then
    echo "Nothing removed. Run again in a terminal to confirm, or add --yes."
    exit 1
  fi
  printf 'Continue? [y/N] '
  read -r answer
  case "$answer" in
    y|Y|yes|YES|Yes) ;;
    *) echo "Nothing removed."; exit 0 ;;
  esac
fi

if [ -f "$STATE/pids" ]; then
  echo "Stopping the running app..."
  while read -r pid; do kill "$pid" 2>/dev/null || true; done < "$STATE/pids"
  sleep 2
fi

removed=()
remove() { if [ -e "$1" ]; then rm -rf "$1"; removed+=("$1"); fi; }

if [ -f "$MANIFEST" ]; then
  while read -r kind a b; do
    case "$kind" in
      dir) [ "$a" = "$CHATS" ] && [ "$ALL" = 0 ] || remove "$a" ;;
      sample)
        if [ -f "$a" ] && [ "$(cksum < "$a" | awk '{print $1}')" = "$b" ]; then remove "$a"; fi ;;
    esac
  done < "$MANIFEST"
fi
remove index_store
remove logs
remove tests/experiment_cache
[ "$ALL" = 1 ] && remove "$CHATS"
find src tests scripts -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
rmdir data 2>/dev/null && removed+=("data (it was empty)")

if [ "$ALL" = 1 ] && [ -n "$OLLAMA" ] && [ -x "$OLLAMA" ]; then
  for model in $MODELS; do
    "$OLLAMA" rm "$model" >/dev/null 2>&1 && removed+=("Ollama model $model")
  done
fi
# Ollama itself: only with --all, and only if scripts/install.sh installed it.
if [ "$ALL" = 1 ] && [ -f "$MANIFEST" ]; then
  while read -r kind how where; do
    [ "$kind" = ollama ] || continue
    case "$how" in
      brew-cask)
        brew uninstall --cask "$where" && removed+=("Ollama (Homebrew $where)") ;;
      app)
        osascript -e 'quit app "Ollama"' 2>/dev/null; sleep 2
        remove "$where" ;;
      linux-script)
        echo "Removing Ollama (installed by scripts/install.sh); this needs your password."
        bin="$(command -v ollama || true)"
        sudo systemctl stop ollama 2>/dev/null; sudo systemctl disable ollama 2>/dev/null
        sudo rm -f /etc/systemd/system/ollama.service
        if [ -n "$bin" ]; then
          sudo rm -rf "$(dirname "$(dirname "$bin")")/lib/ollama"
          sudo rm -f "$bin"
        fi
        sudo userdel ollama 2>/dev/null; sudo groupdel ollama 2>/dev/null
        sudo rm -rf /usr/share/ollama
        removed+=("Ollama (system install and service)") ;;
    esac
  done < "$MANIFEST"
fi
remove .install

if [ ${#removed[@]} -eq 0 ]; then
  echo "Nothing to remove; it is already uninstalled."
else
  echo "Removed:"
  printf '  %s\n' "${removed[@]}"
fi
[ -d data ] && echo "Kept your documents in data/."
[ -d collections ] && echo "Kept your documents in collections/."
if [ "$ALL" = 0 ]; then
  [ -e "$CHATS" ] && echo "Kept your Open WebUI chat history in $CHATS/. Reinstalling picks it up again."
  [ -n "$OLLAMA" ] && echo "Kept Ollama and its models."
  echo "For a complete removal, including chat history and models, run: scripts/uninstall.sh --all"
fi
echo "Deleting this folder also deletes your documents and anything kept above."
