#!/bin/zsh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="${SCRIPT_DIR%/scripts}"

export PYTHONPATH="$ROOT_DIR"

cd "$ROOT_DIR"

if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs -L1)
fi

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload


