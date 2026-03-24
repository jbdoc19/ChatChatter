#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"
STAGE2_SCRIPT="$SCRIPT_DIR/stage2_semantic_search.py"

print_usage() {
  cat <<'EOF'
Usage:
  ./run_stage2.sh setup
  ./run_stage2.sh build
  ./run_stage2.sh query "your search text"
  ./run_stage2.sh interactive

Examples:
  ./run_stage2.sh setup
  ./run_stage2.sh build
  ./run_stage2.sh query "attachment and communication with Caro"
  ./run_stage2.sh interactive
EOF
}

ensure_venv() {
  if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "Virtual environment not found at $SCRIPT_DIR/.venv"
    echo "Run: ./run_stage2.sh setup"
    exit 1
  fi
}

setup_venv() {
  if [[ ! -d "$SCRIPT_DIR/.venv" ]]; then
    python3 -m venv "$SCRIPT_DIR/.venv"
  fi

  "$VENV_PYTHON" -m pip install -r "$SCRIPT_DIR/requirements.txt"
}

main() {
  if [[ $# -lt 1 ]]; then
    print_usage
    exit 1
  fi

  local command="$1"
  shift

  case "$command" in
    setup)
      setup_venv
      ;;
    build)
      ensure_venv
      "$VENV_PYTHON" -u "$STAGE2_SCRIPT" --mode build
      ;;
    query)
      ensure_venv
      if [[ $# -lt 1 ]]; then
        echo "Please provide a search query."
        echo 'Example: ./run_stage2.sh query "Caro WhatsApp conversation"'
        exit 1
      fi
      "$VENV_PYTHON" -u "$STAGE2_SCRIPT" --mode query "$@"
      ;;
    interactive)
      ensure_venv
      "$VENV_PYTHON" -u "$STAGE2_SCRIPT" --mode query
      ;;
    *)
      print_usage
      exit 1
      ;;
  esac
}

main "$@"
