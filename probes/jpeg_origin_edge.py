"""TODO 173 (a): would asking the (0, 0) search's k to carry its strong edges,
as the phase fallback does, keep every real grid and drop the false ones?

Two samples. 400 live JPEGs `clean` restored at k > 1 (the grids to keep), and
the (0, 0) grids `probes/jpeg_phase.py` found on rows cleaned at k = 1 (the
keyboard photo's class). For each, today's `_detect` k and the share of strong
changes on the (0, 0) lattice per axis - the smaller one is what a gate reads.

    taskset -c 0-7 env -u PYTHONPATH PYTHONPATH=$PWD .venv/bin/python probes/jpeg_origin_edge.py
"""
import numpy as np
from PIL import Image

from pad import clean, db as dbmod, features, util

KEPT = (r"SELECT id, path, width / native_w k FROM images TABLESAMPLE SYSTEM (2)"
        r" WHERE state = 'live' AND path ~* '\.jpe?g$' AND native_w < width LIMIT 400")
OLD = "logs/jpeg_phase_origin_ids.txt"


def share(job):
    id_, path, k = job
    try:
        with Image.open(path) as im:
            a = np.asarray(features.fit(im).convert("RGBA"))
        got, _ = clean._detect(a)
    except Exception:
        return id_, k, None, None, None
    ny, nx = clean._strong(a)
    on = []
    for n in (ny, nx):
        at = (np.arange(len(n)) + 1) % k
        on.append(n[at == 0].sum() / max(n.sum(), 1) if n.sum() else None)
    return id_, k, got, *on


def report(name, out):
    out = [o for o in out if o[2] is not None]
    agree = [o for o in out if o[2] == o[1]]
    s = np.array([min(x for x in o[3:] if x is not None) if any(x is not None for x in o[3:]) else -1
                  for o in agree])
    print(f"{name}: {len(out)} read, today's _detect agrees on k for {len(agree)}")
    print(f"  no strong change on either axis: {(s < 0).sum()}")
    for cut in (0.5, 0.7, 0.8, 0.9):
        x = int(((s >= 0) & (s < cut)).sum())
        lo, hi = util.ci(x, len(s))
        print(f"  min-axis share under {cut}: {x} ({x / max(len(s), 1):.3f} [{lo:.3f}, {hi:.3f}])")
    print("  under 0.9:", [(o[0], o[1], round(v, 2)) for o, v in zip(agree, s) if 0 <= v < 0.9][:40])


def main():
    db = dbmod.connect()
    kept = [(r["id"], r["path"], int(r["k"])) for r in db.execute(KEPT)]
    ks = dict(tuple(map(int, l.split())) for l in open(OLD))
    old = [(r["id"], r["path"], ks[r["id"]]) for r in db.execute(
        "SELECT id, path FROM images WHERE id = ANY(?)", (list(ks),))]
    db.close()
    for name, jobs in (("restored at k > 1", kept), ("(0, 0) grid on a k = 1 row", old)):
        report(name, list(util.imap(share, jobs, chunksize=8)))


if __name__ == "__main__":
    main()
