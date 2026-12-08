#!/usr/bin/env bash
# Remove what scripts/install.sh created: .venv, Open WebUI and its data, the index,
# logs and uv's downloads, all inside this folder. Your documents (data/, collections/)
# are kept. The sample document is removed only if you have not changed it.
#   scripts/uninstall.sh         keep the Ollama models (other apps may use them)
#   scripts/uninstall.sh --all   also remove the two Ollama models this app uses, and
#                                Ollama itself if scripts/install.sh installed it
# Safe to run again.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STATE="$ROOT/.install"
MANIFEST="$STATE/manifest"
ALL=0
[ "${1:-}" = "--all" ] && ALL=1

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
      dir) remove "$a" ;;
      sample)
        if [ -f "$a" ] && [ "$(cksum < "$a" | awk '{print $1}')" = "$b" ]; then remove "$a"; fi ;;
    esac
  done < "$MANIFEST"
fi
remove index_store
remove logs
remove tests/experiment_cache
find src tests scripts -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
rmdir data 2>/dev/null && removed+=("data (it was empty)")

OLLAMA="$(command -v ollama || cat "$STATE/ollama_path" 2>/dev/null || true)"
if [ "$ALL" = 1 ] && [ -n "$OLLAMA" ] && [ -x "$OLLAMA" ]; then
  for model in $(sed -nE 's/^(EMBED_MODEL|CHAT_MODEL) = "([^"]*)".*/\2/p' src/config.py); do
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
[ "$ALL" = 0 ] && echo "Kept Ollama and its models (remove them with: scripts/uninstall.sh --all)."
echo "To remove the app completely, delete this folder."
