"""TODO entry 125's yardstick for entry 39: are GIF frames free `frame` positives?

Entry 39 wants ~96 more `/pairs` verdicts so `frame_gate.py`'s AUC has an
interval worth reading. Every animated row already holds frames of one
drawing by construction, and `clean.montage` tiled its keyframes into
`clean_path` with the grid in `image_side.meta` - so cell 0 against cell k is
a `frame` pair nobody has to answer, cleaned by the same stage that wrote the
hand pairs' files.

**The bar, written before the run.** The entry's yardstick is a TOST: the
instrument's score on the free positives within +-0.05 of its score on the 22
hand frames, else the free half is a different population and is dropped.
The score is recall (said `same`), the number 39's gate is built from, with
mean P(same) beside it. Read against what the probe can see: the hand side is
20 of 22, whose own 90% half-width is ~0.10, so **no free sample of any size
can pass +-0.05** - the printed interval is the bound this run does give, and
"not equivalent at 0.05" is the 22 labels speaking unless the interval also
excludes zero.

Same request as `frame_gate.ask`, same prompt, same `caption.prepare`. The
pool is live rows past the gate (the free pairs would be labels), one pair an
image, k drawn uniformly from the cells that differ from cell 0.

  ./gpu-job.sh frame-free .venv/bin/python probes/frame_free.py    # pipeline stopped
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image

import frame_gate
from pad import caption, objects, pg
from pad import db as padb
from pad.util import ci, tmap

OUT = os.path.join(os.path.dirname(__file__), "frame_free.json")
N = 300
BOUND = 0.05


def pair(path, grid, rng):
    """(cell 0, cell k) as RGBA images, or None when no cell differs from 0."""
    # RGBA before the crop: a P-mode montage's transparency index is otherwise a colour
    im = np.asarray(Image.open(path).convert("RGBA"))
    cells = [im[s] for s in objects.cells(im.shape[:2], grid)[:grid["cells"]]]
    ks = [k for k in range(1, len(cells))
          if cells[k].shape == cells[0].shape and (cells[k] != cells[0]).any()]
    if not ks:
        return None
    k = int(rng.choice(ks))
    return Image.fromarray(cells[0]), Image.fromarray(cells[k]), k


def diff(a, b, rng, n=10000, conf=0.90):
    """mean(a) - mean(b) with a bootstrap interval; 90% is the TOST's interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    boots = (a[rng.integers(len(a), size=(n, len(a)))].mean(1)
             - b[rng.integers(len(b), size=(n, len(b)))].mean(1))
    lo, hi = np.percentile(boots, [50 * (1 - conf), 100 - 50 * (1 - conf)])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def main():
    rng = np.random.default_rng(0)
    d = padb.connect()
    # `id % 50`: a 2% slice is ~8,000 gated animated rows, 27x what is asked
    rows = d.execute(
        "SELECT i.id, i.clean_path, s.meta->'grid' FROM images i"
        "  JOIN image_side s ON s.image_id = i.id"
        f" WHERE i.state = 'live' AND {pg.gate_sql()} AND i.n_frames > 1"
        "   AND i.id % 50 = 0 AND (s.meta->'grid'->>'cells')::int >= 2"
        " ORDER BY i.id").fetchall()
    d.commit()
    print(f"pool {len(rows)} gated animated rows in the 2% slice", flush=True)
    rows = [rows[i] for i in rng.permutation(len(rows))]

    tmp = tempfile.mkdtemp(prefix="frame_free_")
    pairs, meta = [], []
    for id_, path, grid in rows:
        if len(pairs) == N:
            break
        grid = json.loads(grid) if isinstance(grid, str) else grid
        try:
            got = pair(path, grid, rng)
        except OSError:
            continue
        if got is None:
            continue
        a, b = (os.path.join(tmp, f"{id_}_{x}.png") for x in "ab")
        got[0].save(a), got[1].save(b)
        pairs.append((a, b, "frame"))
        meta.append({"id": id_, "k": got[2], "cells": grid["cells"]})
    print(f"{len(pairs)} pairs cut; asking", flush=True)
    got = list(tmap(frame_gate.ask, pairs, workers=caption.PARALLEL))
    for m, (_, said, raw, p) in zip(meta, got):
        m.update(said=said, raw=raw, p_same=p)
    json.dump(meta, open(OUT, "w"), indent=1)
    report(meta, json.load(open(frame_gate.OUT)), rng)


def report(free, hand, rng):
    from sklearn.metrics import roc_auc_score
    free = [m for m in free if m["said"] is not None and m["p_same"] is not None]
    frames = [h for h in hand if h["kind"] == "frame"]
    other = [h for h in hand if h["kind"] == "different"]
    k, n = sum(m["said"] == "frame" for m in free), len(free)
    hk, hn = sum(h["said"] == "frame" for h in frames), len(frames)
    print(f"free recall {k}/{n} = {k / n:.3f} [{ci(k, n)[0]:.3f}, {ci(k, n)[1]:.3f}]"
          f"   hand {hk}/{hn} = {hk / hn:.3f} [{ci(hk, hn)[0]:.3f}, {ci(hk, hn)[1]:.3f}]")
    for name, key in (("recall", lambda r: r["said"] == "frame"),
                      ("P(same)", lambda r: r["p_same"])):
        dv, lo, hi = diff([key(m) for m in free], [key(h) for h in frames], rng)
        _, lo95, hi95 = diff([key(m) for m in free], [key(h) for h in frames], rng, conf=0.95)
        print(f"{name}: free - hand {dv:+.3f}, 90% [{lo:+.3f}, {hi:+.3f}],"
              f" 95% [{lo95:+.3f}, {hi95:+.3f}] -> TOST at +-{BOUND}"
              f" {'PASSES' if -BOUND < lo and hi < BOUND else 'does not pass'};"
              f" zero {'excluded' if lo95 > 0 or hi95 < 0 else 'inside'} at 95%")
    # what 39 would read if the free half stood in: its positives against the
    # 32 hand `different` pairs. Exploratory - the TOST above decides pooling.
    neg = np.array([h["p_same"] for h in other])
    for name, pos in (("hand frames", np.array([h["p_same"] for h in frames])),
                      ("free frames", np.array([m["p_same"] for m in free]))):
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        p = np.r_[pos, neg]
        aucs = []
        for _ in range(4000):
            i = np.r_[rng.integers(len(pos), size=len(pos)),
                      len(pos) + rng.integers(len(neg), size=len(neg))]
            aucs.append(roc_auc_score(y[i], p[i]))
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        print(f"AUC {name} ({len(pos)}) vs hand different ({len(neg)}):"
              f" {roc_auc_score(y, p):.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    if sys.argv[1:] == ["--report"]:
        report(json.load(open(OUT)), json.load(open(frame_gate.OUT)), np.random.default_rng(0))
    else:
        main()
