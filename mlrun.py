#!/usr/bin/env python3
"""Compiler workflow integration tool."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from mlrun.cli import main

if __name__ == "__main__":
    main()
