#!/usr/bin/env bash
# setup.sh — Create the virtual environment, install dependencies,
#             and register shell completion for mlrun.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
MLRUN="$SCRIPT_DIR/mlrun.py"

echo "==> Creating virtual environment at $VENV_DIR"
python3 -m venv "$VENV_DIR"

echo "==> Installing dependencies"
"$VENV_DIR/bin/pip" install --upgrade pip -q
"$VENV_DIR/bin/pip" install -r "$SCRIPT_DIR/requirements.txt" -q

# Absolute path to register-python-argcomplete inside the venv
REGISTER="$VENV_DIR/bin/register-python-argcomplete"

echo "==> Registering shell completion"
SHELL_NAME="$(basename "${SHELL:-bash}")"

case "$SHELL_NAME" in
  zsh)
    RC_FILE="$HOME/.zshrc"
    ;;
  bash)
    RC_FILE="$HOME/.bashrc"
    ;;
  *)
    echo "  Shell '$SHELL_NAME' not auto-configured. Add this to your shell rc manually:"
    echo "  eval \"\$($REGISTER $MLRUN)\""
    RC_FILE=""
    ;;
esac

# The eval line uses absolute paths so it works from any directory
COMPLETION_LINE="eval \"\$($REGISTER $MLRUN)\""

if [[ -n "$RC_FILE" ]]; then
  # Remove any old (possibly broken) mlrun completion lines first
  if grep -q "register-python-argcomplete.*mlrun" "$RC_FILE" 2>/dev/null; then
    echo "  Removing old completion entry from $RC_FILE"
    # Use a temp file to avoid in-place issues on macOS
    grep -v "register-python-argcomplete.*mlrun\|# mlrun.py shell completion" \
      "$RC_FILE" > "${RC_FILE}.tmp" && mv "${RC_FILE}.tmp" "$RC_FILE"
  fi

  {
    echo ""
    echo "# mlrun.py shell completion"
    echo "$COMPLETION_LINE"
  } >> "$RC_FILE"
  echo "  Registered in $RC_FILE"
  echo "  Reload with: source $RC_FILE"
fi

echo ""
echo "Done. To use mlrun.py from any directory, add it to PATH:"
echo "  export PATH=\"$SCRIPT_DIR:\$PATH\""
echo ""
echo "Or activate the venv manually:"
echo "  source $VENV_DIR/bin/activate"
