#!/usr/bin/env -S uv run --quiet python
"""Launcher kept for muscle memory: `./status.py [seconds]` == `pad status`.

The shebang goes through `uv run` because the plain `python` it used before is
not on PATH here (only `python3`), and `python3` would miss the venv this
imports `pad` from.

The code lives in pad/status.py.
"""
import sys

from pad.db import connect
from pad.status import report

if __name__ == "__main__":
    report(connect(), int(sys.argv[1]) if len(sys.argv) > 1 else 0)
