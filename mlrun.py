#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
"""Compiler workflow integration tool.

Shell completion setup (one-time):
    source setup.sh
"""
import sys
from pathlib import Path

_here = Path(__file__).parent.resolve()

# If a .venv exists, prepend its site-packages to sys.path so that
# pyyaml and argcomplete are importable without requiring the user to
# activate the venv manually.  We do NOT re-exec (which would break
# argcomplete's fd-based IPC); we just extend the import search path.
_venv_site = _here / ".venv" / "lib"
if _venv_site.exists():
    import glob as _glob
    for _sp in _glob.glob(str(_venv_site / "python*/site-packages")):
        if _sp not in sys.path:
            sys.path.insert(0, _sp)

sys.path.insert(0, str(_here))

from mlrun.cli import main

if __name__ == "__main__":
    main()
