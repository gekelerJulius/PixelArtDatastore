"""The `measure` stage: one decode, every column of `image_stats`.

Three stages collapsed into this one, each time for the same reason and each
time measured first.

`dither` and `aa` ask opposite questions about the same pixels (a checkerboard
of two pure colours against a pixel blended between its neighbours), and were
two stages, each opening, converting and downscaling the same file: **29.8ms
separate against 22.0ms from one open, 1.35x** on 400 uniform live images
(probes/pixels_decode.py, 2026-09-14), with both scores identical to the last
bit on 120 of them.

`stats` - the twelve colour and structure axes in `outliers.measure` - joined
them on the same argument (redesign § 8): both opened `COALESCE(clean_path,
path)`, both wrote columns of the same `image_stats` row, and the decode is
**16.30ms paid twice against 10.47ms paid once, 1.56x**
(probes/stats_pixels_decode.py, n=400). The decode is 21% of the pair, so the
merge is 1.08x on the combined stage, plus one of the two pending scans.

The scoring functions stay in `dither.py`, `aa.py`, `outliers.py` and `geom.py`,
which is where their measurements and their rejected alternatives are written
down. This module is the stage: one query, one decode, twenty columns.

The cost of one predicate for all of them is that adding a stats column
re-pends the decode for `dither` and `aa` too - a decode that column addition
was paying anyway. The four geometry columns of `geom.py` (entry 57) are the
same trade, and the pass that re-measures the corpus on the wider predicate is
the owner's attended step, not a change to ship in one go.
"""

import json

from PIL import Image

from . import aa, dither, dupes, geom, outliers, pg, snow
from .features import on_black, small
from .util import imap
from .db import utcnow

# (column, scorer, the cap that scorer was measured at). Two different caps on
# purpose - aa reads 512 and dither 1200 - which costs one extra NEAREST resize
# of an array already in memory, against a second file decode.
LOCAL = (("dither", dither.of, dither.MAX_SIDE), ("aa", aa.of, aa.MAX_SIDE))
FAILED = dither.FAILED
COLS = [c for c, _, _ in LOCAL] + outliers.COLS + ["snow"] + geom.COLS
# snow's position by name: `geom` joined the end of COLS and both retire sites
# read the row positionally, so `fill` was going to `snow.retire`, which
# retires at share >= 0.6 and returns 1.0 for every image with no alpha.
SNOW = COLS.index("snow")

# One predicate, read by the scheduler and by run() below: a stage whose
# "pending" is written twice is a stage that eventually disagrees with itself.
# It is `measured_at IS NULL` now rather than an anti-join over `image_stats`,
# and the stamp is written in the same statement as the columns.
WHERE = pg.pending("measure")
PENDING = f"SELECT id FROM images i WHERE {WHERE}"

_SQL = (f"INSERT INTO image_stats (image_id, {', '.join(COLS)})"
        f" VALUES (?{',?' * len(COLS)}) ON CONFLICT (image_id) DO UPDATE SET "
        + ", ".join(f"{c}=EXCLUDED.{c}" for c in COLS))


# The twelve outlier axes are read off at most this many pixels, NEAREST like
# every other cap here. 70% of this stage's time was the 7% of images over it
# after `clean` - phone photos and paintings, which native pixel art never is -
# and every axis is a mean, a quantile or a rate that a subsample estimates
# (owner, 2026-09-23). Rows measured before are full-resolution; above the cap
# the two are close, not equal. dither and aa keep their own caps, lower still.
STATS_MAX = 2048 * 2048


def of_image(im, path=None):
    """The COLS of one open image, in order. `clean` calls this on the pixels
    it has just produced, so a freshly cleaned row is measured without a
    second decode (clean.run)."""
    # the local scorers first: `fit` thumbnails in place, so measure()
    # has to be the last thing to look at this image. `snow` reads alpha,
    # which the RGB copy below has dropped.
    st_ = snow.of(im)
    # geom on the native grid, for the same reason as `snow`: the resize below
    # is for the outlier axes, and a `tile_unit` of the shrunken copy is not
    # the grid the art is drawn on.
    g = geom.of(im)
    rgb = on_black(im)
    a = {cap: small(rgb, cap) for _, _, cap in LOCAL}
    local = [fn(a[cap]) for _, fn, cap in LOCAL]
    if im.width * im.height > STATS_MAX:
        f = (STATS_MAX / (im.width * im.height)) ** 0.5
        im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))),
                       Image.NEAREST)
    st = outliers.measure(path, im=im)
    return (*local, *(st[c] for c in outliers.COLS), st_, g[0], g[1],
            # bbox is JSONB, so the list goes in as the text psycopg writes
            json.dumps(g[2]) if g[2] is not None else None, g[3])


def _job(args):
    """(id, *columns). A failure is all-FAILED/NULL, never an exception.

    A row that cannot be measured must not be retried forever: it would starve
    every cheaper stage below it, which has happened.
    """
    id_, path = args
    try:
        with Image.open(path) as im:
            return (id_, *of_image(im, path), None)
    except Exception as e:
        return (id_, *(FAILED,) * len(LOCAL), *(None,) * (len(COLS) - len(LOCAL)),
                e.with_traceback(None))   # see clean._restore_to


def run(db, limit=None, where="true", commit_every=64):
    """Measure every pending image. Resumable; yields (id, err)."""
    rows = db.execute(dupes.first(
        "SELECT id, COALESCE(clean_path, path) p FROM images i",
        f"({where}) AND {WHERE}", limit)).fetchall()

    def flush(batch):
        db.executemany(_SQL, [r[:-1] for r in batch])
        # the stamp and the columns in one transaction: the row must not be
        # able to hold a measurement and still pend for one (pg.py, § 5)
        db.executemany("UPDATE images SET measured_at=? WHERE id=?",
                       [(utcnow(), r[0]) for r in batch])
        for r in batch:
            snow.retire(db, r[0], r[1 + SNOW])
        db.commit()
        batch.clear()

    # Buffer, then write. Measuring is milliseconds, so a commit per row was
    # mostly transaction overhead - but writing each result as it arrived held
    # a transaction open across imap's wait for the next worker, i.e. for as
    # long as the slowest image in the batch took. The waiting now happens with
    # nothing open.
    batch = []
    for row in imap(_job, [(r["id"], r["p"]) for r in rows], chunksize=16):
        batch.append(row)
        if len(batch) >= commit_every:
            flush(batch)
        yield row[0], row[-1]
    if batch:
        flush(batch)
