#!/usr/bin/env python
"""Launcher kept for muscle memory: `./browse.py [port] [host]` == `pad browse`.

The code lives in pad/browse.py.
"""
import sys

from pad.browse import serve

if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8800, *sys.argv[2:3])
