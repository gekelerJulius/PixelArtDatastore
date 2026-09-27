"""Entry 98's coverage table: for each task `probes/multitask.py` scores, how
many labelled images a VISReg vector can still be computed for.

    env -u PYTHONPATH .venv/bin/python probes/label_coverage.py

have = a viscache row or a file on disk; url = neither, but `image_side.meta`
keeps a url; gone = neither. Labels are read the way `multitask.load` reads them.
"""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, ".")

from pad import db, facets, medium, suspects, viscache  # noqa: E402

SEEN = ("outline", "viewpoint", "dither", "edges")

c = db.connect()
cached = set(viscache.Cache().ids.tolist())
lab = {}
_, y, ids, _ = suspects._training(c)
lab["reject 1.0"] = {int(i) for i, v in zip(ids, y) if v == 1.0}
lab["reject 0.0"] = {int(i) for i, v in zip(ids, y) if v == 0.0}
med = medium.labels(c)
lab["pixel 1"] = {i for i, (p, _) in med.items() if p == 1}
lab["pixel 0"] = {i for i, (p, _) in med.items() if p == 0}
kinds = Counter(k for _, k in med.values() if k not in (None, medium.PIXEL))
lab["kind"] = {i for i, (_, k) in med.items()
               if k not in (None, medium.PIXEL) and kinds[k] >= medium.MIN_KIND}
for a in SEEN:
    key = dict(c.execute("SELECT image_id, value FROM image_facts WHERE source = 'human'"
                         " AND attr = ? AND value <> ?", (a, facets.UNCLEAR)))
    n = Counter(key.values())
    lab[a] = {i for i, v in key.items() if n[v] >= 5}

allids = list(set().union(*lab.values()))
path = dict(c.execute("SELECT id, path FROM images WHERE id = ANY(?)", (allids,)))
url = {i for i, in c.execute("SELECT image_id FROM image_side WHERE image_id = ANY(?)"
                             " AND meta->>'url' IS NOT NULL", (allids,))}
print(f"{'task':12} {'labels':>7} {'have':>7} {'url':>6} {'gone':>6}")
for t, s in lab.items():
    have = {i for i in s if i in cached or (path.get(i) and os.path.exists(path[i]))}
    u = {i for i in s - have if i in url}
    print(f"{t:12} {len(s):7,} {len(have):7,} {len(u):6,} {len(s) - len(have) - len(u):6,}")
