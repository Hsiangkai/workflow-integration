#!/usr/bin/env bash
# setup.sh — Create the virtual environment and install dependencies.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "==> Creating virtual environment at $VENV_DIR"
python3 -m venv "$VENV_DIR"

echo "==> Installing dependencies"
"$VENV_DIR/bin/pip" install --upgrade pip -q
"$VENV_DIR/bin/pip" install -r "$SCRIPT_DIR/requirements.txt" -q

echo ""
echo "Done. To use mlrun.py from any directory, add it to PATH:"
echo "  export PATH=\"$SCRIPT_DIR:\$PATH\""
echo ""
echo "Or activate the venv manually:"
echo "  source $VENV_DIR/bin/activate"
