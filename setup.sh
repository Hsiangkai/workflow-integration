#!/usr/bin/env bash
# setup.sh — Create the virtual environment, install dependencies,
#             and register shell completion for mlrun.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "==> Creating virtual environment at $VENV_DIR"
python3 -m venv "$VENV_DIR"

echo "==> Installing dependencies"
"$VENV_DIR/bin/pip" install --upgrade pip -q
"$VENV_DIR/bin/pip" install -r "$SCRIPT_DIR/requirements.txt" -q

echo "==> Registering shell completion"
# Detect shell
SHELL_NAME="$(basename "${SHELL:-bash}")"

case "$SHELL_NAME" in
  zsh)
    COMPLETION_LINE='eval "$(register-python-argcomplete mlrun.py)"'
    RC_FILE="$HOME/.zshrc"
    ;;
  bash)
    COMPLETION_LINE='eval "$(register-python-argcomplete mlrun.py)"'
    RC_FILE="$HOME/.bashrc"
    ;;
  *)
    echo "  Shell '$SHELL_NAME' not auto-configured. Run manually:"
    echo '  eval "$(register-python-argcomplete mlrun.py)"'
    COMPLETION_LINE=""
    RC_FILE=""
    ;;
esac

if [[ -n "$COMPLETION_LINE" && -n "$RC_FILE" ]]; then
  if grep -qF "register-python-argcomplete mlrun.py" "$RC_FILE" 2>/dev/null; then
    echo "  Completion already registered in $RC_FILE"
  else
    {
      echo ""
      echo "# mlrun.py shell completion"
      echo "$COMPLETION_LINE"
    } >> "$RC_FILE"
    echo "  Registered in $RC_FILE — restart your shell or run: source $RC_FILE"
  fi
fi

echo ""
echo "Done. Activate the environment with:"
echo "  source $VENV_DIR/bin/activate"
