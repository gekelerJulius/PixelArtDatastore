"""The two arithmetic SEEN attributes, from one decode.

`dither` and `aa` ask opposite questions about the same pixels (a checkerboard
of two pure colours against a pixel blended between its neighbours), and they
were two stages, each opening, converting and downscaling the same file. The
decode is the cost, not the arithmetic: on 400 uniform live images the pair is
**29.8ms separate against 22.0ms from one open, 1.35x** (probes/pixels_decode.py,
2026-09-14), and both scores come out identical to the last bit on 120 of them
because nothing changed but where the decode happens. Over 689,529 rows that is
5.7h against 4.2h single-process.

The scoring functions stay in `dither.py` and `aa.py`, which is where their
measurements and their rejected alternatives are written down. This module is
the stage: one query, one decode, two columns.
"""
from PIL import Image

from . import aa, dither, dupes
from .features import small
from .util import imap

# (stats column, scorer, the cap that scorer was measured at). Two different
# caps on purpose - aa reads 512 and dither 1200 - which costs one extra
# NEAREST resize of an array already in memory, against a second file decode.
COLS = (("dither", dither.of, dither.MAX_SIDE), ("aa", aa.of, aa.MAX_SIDE))
FAILED = dither.FAILED

# one predicate, read by the scheduler and by run() below: a stage whose
# "pending" is written twice is a stage that eventually disagrees with itself.
# "missing either column", so a store that filled only one of them - every
# store built before the two stages merged - finishes the other.
WHERE = ("clean_path IS NOT NULL AND NOT EXISTS"
         " (SELECT 1 FROM stats s WHERE s.image_id = i.id"
         "  AND s.dither IS NOT NULL AND s.aa IS NOT NULL)")
PENDING = "SELECT id FROM images i WHERE " + WHERE

_SET = ", ".join(f"{c}=excluded.{c}" for c, _, _ in COLS)
_SQL = (f"INSERT INTO stats (image_id, {', '.join(c for c, _, _ in COLS)})"
        f" VALUES (?,?,?) ON CONFLICT(image_id) DO UPDATE SET {_SET}")


def _job(args):
    id_, path = args
    try:
        im = Image.open(path).convert("RGB")
        a = {cap: small(im, cap) for _, _, cap in COLS}
        return (id_, *(fn(a[cap]) for _, fn, cap in COLS))
    except Exception:
        return (id_, *(FAILED,) * len(COLS))


def run(db, limit=None, commit_every=256):
    """Score every image missing either column. Resumable; yields (id, dither, aa)."""
    rows = db.execute(
        "SELECT id, COALESCE(clean_path, path) p FROM images i WHERE " + WHERE
        + f" ORDER BY {dupes.last()}"
        + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    batch = []
    for row in imap(_job, [(r["id"], r["p"]) for r in rows], chunksize=16):
        batch.append(row)
        if len(batch) >= commit_every:      # buffered, for outliers.run's reason:
            db.executemany(_SQL, batch)     # holding the write lock across the
            db.commit()                     # pool's wait is `database is locked`
            batch.clear()                   # in the other lane and the scraper.
        yield row
    if batch:
        db.executemany(_SQL, batch)
        db.commit()
