#!/usr/bin/env python
"""The `measure` stage's rate before and after the four geometry columns (entry 57).

The same 400 live rows both times: ids are fixed by `md5(id::text)`, so the two
runs see the same files. A throwaway warm pass runs first, because the timed
pass reads the same 400 files from the page cache - measured on a cold cache,
the second run would win on the cache and not on the code.

Nothing goes through `pixels.run()`: it selects *pending* rows, so measuring
these 400 (already measured) would mean clearing `measured_at`, and its flush
calls `snow.retire`, which can retire images. The write here is `pixels._job`
into `pixels._SQL`, committing per 64, with no stamp and no retire.

The recomputed old columns are checked against the stored ones before anything
is written: the upsert rewrites them too, so a change to `dither` or an outlier
axis would be this stage silently re-scoring 8.5M rows.

    taskset -c 8-19 env PYTHONPATH=. .venv/bin/python probes/pixels_geometry.py

Run once before the columns exist (the before-rate), then again after; the two
prints are the pair.
"""
import time

from pad import geom, outliers, pixels
from pad.db import connect
from pad.util import ci

N = 400
COMMIT = 64

# the columns the stage wrote before entry 57, in the same order as COLS
OLD = [c for c, _, _ in pixels.LOCAL] + outliers.COLS + ["snow"]


def rows_of(db):
    return db.execute(
        "SELECT id, COALESCE(clean_path, path) p FROM images"
        " WHERE state = 'live' AND clean_path IS NOT NULL AND measured_at IS NOT NULL"
        " ORDER BY md5(id::text) LIMIT ?", (N,)).fetchall()


def stored(db, ids):
    """The old columns as the store holds them now, by id."""
    out = {}
    for k in range(0, len(ids), 500):
        for r in db.execute(f"SELECT image_id, {', '.join(OLD)} FROM image_stats"
                            " WHERE image_id = ANY(?)", (ids[k:k + 500],)):
            out[r["image_id"]] = tuple(r[c] for c in OLD)
    return out


def timed(rows):
    """Every job, timed. Returns (results, seconds)."""
    t0 = time.perf_counter()
    out = [pixels._job((r["id"], r["p"])) for r in rows]
    return out, time.perf_counter() - t0


def write(db, results):
    """The upsert, per 64, no stamp and no retire (see the header)."""
    for k in range(0, len(results), COMMIT):
        db.executemany(pixels._SQL, [r[:-1] for r in results[k:k + COMMIT]])
        db.commit()
        print(f"  wrote {k + COMMIT}/{len(results)}", flush=True)


def interleaved(rows):
    """The stage with geom and without it, alternating row by row over the same
    files.

    Running the whole set with geom and then the whole set without was the
    store's live state in miniature: the pair's sign flipped between two runs
    of this probe (+5.78 ms/img, then -9.61), so the two arms have to see the
    same state, which row-by-row alternation gives.
    """
    real = geom.of
    out = {"with geom": 0.0, "without geom": 0.0}
    for r in rows:
        for name, fn in (("with geom", real),
                         ("without geom", lambda im: (None, None, None, None))):
            geom.of = fn
            t0 = time.perf_counter()
            pixels._job((r["id"], r["p"]))
            out[name] += time.perf_counter() - t0
    geom.of = real
    return out


def check(db, n=400):
    """The old columns recomputed on rows this probe has never written, against
    what the store holds. The fixed 400 ids get overwritten by the pass above,
    so the agreement with the store as it stands has to be measured on a sample
    the probe leaves alone. Nothing is written here.
    """
    rows = db.execute(
        "SELECT id, COALESCE(clean_path, path) p FROM images"
        " WHERE state = 'live' AND clean_path IS NOT NULL AND measured_at IS NOT NULL"
        " ORDER BY md5(id::text || 'b') LIMIT ?", (n,)).fetchall()
    ids = [r["id"] for r in rows]
    stored_rows = stored(db, ids)
    real, geom.of = geom.of, lambda im: (None, None, None, None)
    diff = {c: 0 for c in OLD}
    hit = 0
    for r in rows:
        got = pixels._job((r["id"], r["p"]))[1:1 + len(OLD)]
        s = stored_rows.get(r["id"])
        if s is None:
            hit += 1
            continue
        for c, g, v in zip(OLD, got, s):
            if g != v:
                diff[c] += 1
    geom.of = real
    print(f"fresh sample {n} rows, {hit} with no image_stats row", flush=True)
    for c in OLD:
        lo, hi = ci(diff[c], n - hit)
        print(f"  {c:12s} {diff[c]:3d}/{n - hit}  [{lo:.4f}, {hi:.4f}]", flush=True)

if __name__ == "__main__":
    db = connect()
    rows = rows_of(db)
    ids = [r["id"] for r in rows]
    before = stored(db, ids)
    print(f"{len(rows)} rows, {len(ids)} ids, {len(before)} stored rows", flush=True)
    # throwaway: the timed pass below reads the same files the warm pass just read
    print("warm pass", flush=True)
    timed(rows)

    results, dt = timed(rows)
    print(f"rate {dt / len(rows) * 1000:6.2f} ms/img  ({len(rows) / dt:5.1f}/s)"
          f"  over {len(rows)} rows in {dt:.1f}s", flush=True)

    # the old columns must be the ones the store already holds, to the bit
    n = len(results)
    diff = {c: 0 for c in OLD}
    worst = []
    for r in results:
        got, s = r[1:1 + len(OLD)], before.get(r[0])
        for c, g, v in zip(OLD, got, s):
            if g != v:
                diff[c] += 1
        if s is not None and got != s:
            worst.append((r[0], [(c, g, v) for c, g, v in zip(OLD, got, s) if g != v]))
    print("old columns recomputed != stored:", flush=True)
    for c in OLD:
        lo, hi = ci(diff[c], n)
        print(f"  {c:12s} {diff[c]:3d}/{n}  [{lo:.3f}, {hi:.3f}]", flush=True)
    for id_, d in worst[:6]:
        print(f"  {id_}: {d[:3]}", flush=True)

    write(db, results)

    pair = interleaved(rows)
    for name, t in pair.items():
        print(f"{name:12s} {t / len(rows) * 1000:6.2f} ms/img  ({len(rows) / t:5.1f}/s)", flush=True)
    d = pair["with geom"] - pair["without geom"]
    print(f"geom costs {d / len(rows) * 1000:5.2f} ms/img  "
          f"({pair['with geom'] / pair['without geom']:.3f}x)", flush=True)

    # what the new columns look like on this sample, if they exist
    new = [c for c in pixels.COLS if c not in OLD]
    if new:
        pos = [pixels.COLS.index(c) for c in new]
        vals = [[r[1 + p] for r in results] for p in pos]
        for c, v in zip(new, vals):
            hit = sum(x is not None for x in v)
            num = [x for x in v if isinstance(x, (int, float))]
            print(f"  {c}: {hit}/{n} non-null {ci(hit, n)}", flush=True)
            if num:
                print(f"      p50 {sorted(num)[len(num) // 2]}  "
                      f"min {min(num)}  max {max(num)}", flush=True)

    check(db)
