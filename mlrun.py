#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Compiler workflow integration tool.

Shell completion setup (one-time):
    source setup.sh          # creates .venv and registers tab completion
    # — or manually —
    eval "$(register-python-argcomplete mlrun.py)"
"""
import sys
from pathlib import Path

# Prefer the project's own .venv if it exists
_here = Path(__file__).parent.resolve()
_venv_python = _here / ".venv" / "bin" / "python3"
if _venv_python.exists() and Path(sys.executable).resolve() != _venv_python.resolve():
    import subprocess
    sys.exit(subprocess.call([str(_venv_python)] + sys.argv))

sys.path.insert(0, str(_here))

from mlrun.cli import main

if __name__ == "__main__":
    main()
