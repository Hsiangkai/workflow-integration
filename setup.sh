#!/usr/bin/env bash
# setup.sh — Create the virtual environment and install dependencies.
#
# Run directly:  bash setup.sh   or   ./setup.sh
# Do NOT source this script — sourcing would apply 'set -e' to your shell.

if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    echo "ERROR: setup.sh must be run directly, not sourced."
    echo "  Use:  bash setup.sh   or   ./setup.sh"
    return 1
fi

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
