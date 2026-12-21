"""Pair two one3_holes.py reads of the same rows and holes (same --first, --sizes order and seed) by row: B minus A of
each size's fragment log ratio and lone-share difference, with a bootstrap 95% interval.

    .venv/bin/python probes/palette/holes_pair.py A.json B.json
"""
import json
import sys

import numpy as np

sys.path[:0] = ["."]
from pad.util import boot


def main():
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    for s, ra in a["sizes"].items():
        rb = b["sizes"][s]
        assert ra["rows"] == rb["rows"], "not the same rows"
        for k in ("frag_log", "lone"):
            d = np.array(rb["per_row"][k]) - np.array(ra["per_row"][k])
            lo, hi = boot(np.mean, d)
            print(f"hole {s} px  {k:8s} B - A {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  n {len(d)}  "
                  f"B lower on {np.mean(d < 0):.0%} of rows")


if __name__ == "__main__":
    main()
