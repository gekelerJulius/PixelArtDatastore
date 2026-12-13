"""Which live JPEGs does today's `_detect` (the edge test on luma, at every k
and phase) give a different grid than the one they were cleaned with? Writes
their ids, so `pad clean --redo` touches only those.

Not a plain `--redo` over every JPEG: `run` counts any lossy row as rewritten,
so it would drop the vector, stats and gate scores of all 144k and re-run
reject and medium on pixels that did not change. The test is restore's own:
`_detect`, then the guard that a real factor only removes colours. The stored
k is `width / native_w`. A row whose k is unchanged but whose phase moved is
not caught - the old search only had (0, 0), so it is a k > 1 row restored
at (0, 0) that now finds the same k elsewhere, which the lattice test makes
rare.

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/jpeg_phase.py

Resumes: `util.imap` keeps order, so an existing OUT is appended to from past
its last id (the unchanged rows after it are read again, seconds). The 2026-10-22
run was stopped at 120,000 read with 3 unreadable, which this run cannot see.
"""
import os
from collections import Counter

import numpy as np
from PIL import Image

from pad import clean, db as dbmod, features, util

WHERE = r"state = 'live' AND path ~* '\.jpe?g$' AND native_w IS NOT NULL"   # unclean rows get today's _detect anyway
OUT = "logs/jpeg_grid_ids.txt"


def found(job):
    id_, path, was = job
    try:
        with Image.open(path) as im:
            a = np.asarray(features.fit(im).convert("RGBA"))
        k, med = clean._detect(a)
    except Exception:
        return id_, was, None
    n = lambda x: len(np.unique(features._as_uint32(x.reshape(-1, 4))))
    if k > 1 and n(med.astype(np.uint8)) > n(a):
        k = 1
    return id_, was, k


def kind(was, k):
    return "same" if was == k else "k>1 -> 1" if k == 1 else "1 -> k>1" if was == 1 else "k -> other k"


def main():
    db = dbmod.connect()
    jobs = [(r["id"], r["path"], max(1, round(r["width"] / r["native_w"]))) for r in db.execute(
        f"SELECT id, path, width, native_w FROM images WHERE {WHERE} ORDER BY id")]
    db.close()
    total = jobs
    last = max((int(l.split()[0]) for l in open(OUT)), default=0) if os.path.exists(OUT) else 0
    jobs = [j for j in jobs if j[0] > last]
    print(f"resuming after id {last}: {len(jobs):,} left" if last else "", flush=True)
    print(f"{len(total):,} live JPEGs, {sum(j[2] > 1 for j in total):,} stored at k > 1", flush=True)
    seen, bad, c = 0, 0, Counter()
    with open(OUT, "a") as f:
        for id_, was, k in util.imap(found, jobs, chunksize=16):
            seen += 1
            if k is None:
                bad += 1
            else:
                c[kind(was, k)] += 1
                if k != was:
                    f.write(f"{id_} {was} {k}\n")
                    f.flush()
            if seen % 5000 == 0:
                print(f"  {seen:,} read, {bad} unreadable: {dict(c)}", flush=True)
    # the totals are the whole file's, so a resumed run reports the corpus -
    # less the ids retired since an earlier part wrote them (the gate, a dupe)
    live = {j[0] for j in total}
    c = Counter(kind(int(w), int(k)) for i, w, k in (l.split() for l in open(OUT))
                if int(i) in live)
    n = len(total) - bad
    c["same"] = n - sum(c.values())
    stored = {"k>1 -> 1": sum(j[2] > 1 for j in total), "1 -> k>1": sum(j[2] == 1 for j in total)}
    for what in ("k>1 -> 1", "1 -> k>1", "k -> other k"):
        lo, hi = util.ci(c[what], n)
        print(f"{what}: {c[what]:,} of {n:,} ({c[what] / max(n, 1):.4f} [{lo:.4f}, {hi:.4f}])"
              + (f", {c[what] / stored[what]:.3f} of the {stored[what]:,} it starts from"
                 if what in stored else ""))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
