"""Two runs of `probes/multitask.py`, arm against arm, on the same test rows.

Both runs draw identical folds - reject's depend on SigLIP2 and the seeds, the
rest on families and the seeds - so a representation added with `--extra` is
paired against the SigLIP2-only run exactly as each arm is paired against base.
Also reads `edges` inside `reddit:PixelArt`, the bar that entry actually has:
0.568, the within-source majority (§ 14bn).

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.multitask_compare multitask_dino_s16.json
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python -m probes.multitask_compare --within multitask.json

A second path names the SigLIP2-only run to pair against, in place of
`multitask.json` - the `--rows` run on the same rows, which is what `--extra`
now needs:

    ... -m probes.multitask_compare multitask_visreg_gate.json multitask_rows_visreg_gate.json

`--within` pairs arms inside one run instead: `stack` - `lgbm` and `mlp` - `solo`
are what the other tasks' labels are worth, and `stack` - `rule` is whether a
learned head beats what dither and edges ship.
"""
import json
import sys
from collections import Counter

import numpy as np

from pad import db as dbmod
from probes import multitask as mt

WITHIN = (("stack", "lgbm"), ("mlp", "solo"), ("stack", "rule"))


def arrays(rep, arm, seed):
    k = [i for i, _ in enumerate(rep["test"]) if i // (len(rep["test"]) // len(mt.SEEDS)) == seed]
    return (np.concatenate([rep["test"][i] for i in k]),
            np.concatenate([np.asarray(rep["pred"][arm][i]) for i in k]))


def within(path):
    r = json.loads((dbmod.STORE / path).read_text())
    db = dbmod.connect()
    for t, rep in r["tasks"].items():
        for hi_arm, lo_arm in WITHIN:
            if lo_arm not in rep["pred"]:
                continue
            per, lo, hi = [], [], []
            for seed in mt.SEEDS:
                ids, p = arrays(rep, hi_arm, seed)
                _, q = arrays(rep, lo_arm, seed)
                y = np.array(arrays_label(db, t, ids)[1])
                per.append(mt.metric(t, y, p) - mt.metric(t, y, q))
                a, b = mt.paired(t, y, p, q)
                lo.append(a)
                hi.append(b)
            print(f"  {t:<9} {hi_arm} - {lo_arm:<5} {np.mean(per):+.4f} [{np.mean(lo):+.4f}, {np.mean(hi):+.4f}]",
                  flush=True)


def main():
    if sys.argv[1] == "--within":
        return within(sys.argv[2])
    a = json.loads((dbmod.STORE / sys.argv[2] if len(sys.argv) > 2 else mt.OUT).read_text())
    b = json.loads((dbmod.STORE / sys.argv[1]).read_text())
    db = dbmod.connect()
    for t in mt.TASKS:
        if t not in a["tasks"] or t not in b["tasks"]:
            continue
        ra, rb = a["tasks"][t], b["tasks"][t]
        ya = {}
        for arm in rb["pred"]:
            if arm == "base":
                continue
            per, lo, hi = [], [], []
            for seed in mt.SEEDS:
                ids, pa = arrays(ra, arm, seed)
                idb, pb = arrays(rb, arm, seed)
                assert (ids == idb).all(), "the two runs drew different folds"
                if seed not in ya:
                    lab = dict(zip(*arrays_label(db, t, ids)))
                    ya[seed] = np.array([lab[int(i)] for i in ids])
                y = ya[seed]
                per.append(mt.metric(t, y, pb) - mt.metric(t, y, pa))
                l, h = mt.paired(t, y, pb, pa)
                lo.append(l)
                hi.append(h)
            print(f"  {t:<9} {arm:<6} {sys.argv[1][:-5]} - siglip2 {np.mean(per):+.4f}"
                  f" [{np.mean(lo):+.4f}, {np.mean(hi):+.4f}]", flush=True)
    src = dict(db.execute("SELECT id, source FROM images"))
    key = dict(db.execute("SELECT image_id, value FROM image_facts WHERE source = 'human' AND attr = 'edges'"))
    for name, r in (("siglip2", a), (sys.argv[1][:-5], b)):
        rep = r["tasks"]["edges"]
        for arm in rep["pred"]:
            acc = []
            for seed in mt.SEEDS:
                ids, p = arrays(rep, arm, seed)
                inside = np.array([src.get(int(i)) == "reddit:PixelArt" for i in ids])
                y = np.array([key[int(i)] for i in ids])
                acc.append((np.mean(p[inside] == y[inside]), inside.sum(),
                            Counter(y[inside]).most_common(1)[0][1] / inside.sum()))
            print(f"  edges in r/PixelArt  {name:<10} {arm:<6} {np.mean([x[0] for x in acc]):.3f}"
                  f" on {acc[0][1]} (majority {acc[0][2]:.3f})", flush=True)


def arrays_label(db, t, ids):
    """(ids, labels) for task t, read the way `multitask.load` reads them."""
    d = LABELS.setdefault(t, _labels(db, t))
    return list(map(int, ids)), [d[int(i)] for i in ids]


LABELS = {}


def _labels(db, t):
    from pad import medium, suspects
    if t == "reject":
        _, y, ids, _ = suspects._training(db)
        return dict(zip(map(int, ids), map(float, y)))
    if t in ("pixel", "kind"):
        return {i: (float(p) if t == "pixel" else k) for i, (p, k) in medium.labels(db).items()}
    return dict(db.execute("SELECT image_id, value FROM image_facts WHERE source = 'human' AND attr = ?", (t,)))


if __name__ == "__main__":
    main()
