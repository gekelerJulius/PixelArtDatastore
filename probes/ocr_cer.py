"""Entry 182's kill-gate: can an off-the-shelf OCR read the bench's quoted strings in the reals, and in a draw?
Per prompt that quotes text: character error rate (edit distance / len) of the best OCR'd line against each quoted
string, case-folded, for the matched real and the draw.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/ocr_cer.py DRAWDIR"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objects_text import ocr_input  # noqa: E402
from prompt_clip import BENCH  # noqa: E402


def cer(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1] / max(len(a), 1)


def main(d):
    from rapidocr import RapidOCR
    from pad import bg, db
    eng = RapidOCR(params={"Global.log_level": "error"})
    prompts = [p if isinstance(p, str) else p[0] for p in json.load(open("scratchpad/scene128_retr/prompts.json"))]
    ids = json.load(open(f"{BENCH}/real_ids.json"))
    path = {r[0]: r[1] for r in db.connect().execute(
        f"SELECT id, clean_path FROM images WHERE id IN ({','.join(map(str, ids))})")}

    def best(p, want):
        r = eng(np.asarray(ocr_input(bg.open_rgba(p))))
        got = [t.lower() for t in (r.txts or [])]
        return min([cer(w, g) for w in want for g in got] or [1.0]), got
    rows = []
    for j, p in enumerate(prompts):
        want = [q.lower() for q in re.findall(r'"([^"]{2,})"', p)]
        if want:
            rows.append((j, want[0], best(path[ids[j]], want), best(f"{d}/pal_{j:03d}.png", want)))
    for j, w, (cr, gr), (cd, gd) in rows:
        print(f"{j:3d} {w[:30]!r:34} real {min(cr,1):.2f} {gr[:2]}  draw {min(cd,1):.2f} {gd[:2]}")
    print(f"n={len(rows)} mean CER real {np.mean([min(r[2][0],1) for r in rows]):.3f}  draw {np.mean([min(r[3][0],1) for r in rows]):.3f}"
          f"  exact(<=0.1) real {sum(r[2][0]<=.1 for r in rows)} draw {sum(r[3][0]<=.1 for r in rows)}")


if __name__ == "__main__":
    main(sys.argv[1])
