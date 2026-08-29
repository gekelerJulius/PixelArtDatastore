#!/usr/bin/env python
"""Launcher kept for muscle memory: `./status.py [seconds]` == `pad status`.

The code lives in pad/status.py.
"""
import sys

from pad.db import connect
from pad.status import report

if __name__ == "__main__":
    report(connect(), int(sys.argv[1]) if len(sys.argv) > 1 else 0)
