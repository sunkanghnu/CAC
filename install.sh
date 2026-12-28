#!/usr/bin/env bash
# Create a virtual environment and install the dependencies.
# Usage: ./install.sh [--optional]
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
VENV=.venv

if [ ! -d "$VENV" ]; then
  "$PY" -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r requirements.txt

if [ "${1:-}" = "--optional" ]; then
  "$VENV/bin/python" -m pip install -r requirements-optional.txt
fi

"$VENV/bin/python" data/prepare.py --status
echo
echo "Done. Activate with: source $VENV/bin/activate"
