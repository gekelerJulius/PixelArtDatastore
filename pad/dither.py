"""Is this image dithered? A 2x2 checkerboard count on the native grid.

`stats.dither` exists for one reason: `dither` is 10% prevalence, so a uniform
label deck buys about one positive per ten cards and the answer key had **9 of
them** - every AUC on it +-0.19 wide (TODO entry 32). Ordering a sub-deck by
this score fills the minority class in tens of cards instead of hundreds.

**AUC 0.785 [0.602, 0.968]**, and five richer features were tried and lost
(docs/measured/attributes.md § 14ab): multi-scale lattice steps 1-4 (0.777), quarter-tone
Bayer windows (0.746), isolated specks (0.712), autocorrelation of the high-pass
residual (0.573), and peak-to-median of the high-frequency power spectrum
(0.404 - worse than chance). The spectral failure is the instructive one: pixel
art is *already* periodic, so peakiness separates nothing, and the constraint
that does work - the two alternating colours being close - is thrown away before
a spectrum starts. "Try more scales" was the wrong axis.

Two traps this cost. `clean_path` is **already** at the native grid, so dividing
by `pixel_scale` again takes the AUC to 0.632. And `351173` is stipple, not a
lattice: it scores exactly 0.0000 here, `specks` sees it, and `specks` is 0.86
on photographs, so that footprint is only reachable behind the notpix gate.
"""
import numpy as np
from PIL import Image

from . import dupes
from .util import imap

# |dRGB|_1 between the two alternating colours. A checkerboard of two *unrelated*
# colours is a chequered floor tile, not dithering; the whole point of dithering
# is that the eye is meant to average the pair into one tone.
NEAR = 120
# a failed decode, so the row leaves the pending set rather than starving every
# stage below it (CLAUDE.md: a row that fails permanently has to be healed or
# retired). Negative, not 0.0, because 0.0 is a real answer - stipple scores it.
FAILED = -1.0
# 116 img/s corpus-wide is measured at this cap; the lattice is a local property,
# so a 12000px sheet costs nothing extra by being read small.
MAX_SIDE = 1200


def score(path):
    """Fraction of 2x2 windows that are a near-colour checkerboard."""
    im = Image.open(path).convert("RGB")
    if max(im.size) > MAX_SIDE:
        f = MAX_SIDE / max(im.size)
        im = im.resize((max(4, int(im.width * f)), max(4, int(im.height * f))),
                       Image.NEAREST)
    a = np.asarray(im, dtype=np.int16)
    if min(a.shape[:2]) < 2:
        return 0.0
    tl, tr, bl, br = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return float(((tl == br).all(-1) & (tr == bl).all(-1) & (tl != tr).any(-1)
                  & (np.abs(tl - tr).sum(-1) <= NEAR)).mean())


# one predicate, read by the scheduler and by run() below: a stage whose
# "pending" is written twice is a stage that eventually disagrees with itself.
WHERE = ("clean_path IS NOT NULL AND NOT EXISTS"
         " (SELECT 1 FROM stats s WHERE s.image_id = i.id AND s.dither IS NOT NULL)")
PENDING = "SELECT id FROM images i WHERE " + WHERE


def _job(args):
    id_, path = args
    try:
        return id_, score(path)
    except Exception:
        return id_, FAILED


def run(db, limit=None, commit_every=256):
    """Score every image with no `stats.dither` yet. Resumable; yields (id, v)."""
    rows = db.execute(
        "SELECT id, COALESCE(clean_path, path) p FROM images i WHERE " + WHERE
        + f" ORDER BY {dupes.last()}"
        + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    # upsert: `stats` already holds twelve measured columns for these rows and a
    # REPLACE would blank them.
    sql = ("INSERT INTO stats (image_id, dither) VALUES (?,?)"
           " ON CONFLICT(image_id) DO UPDATE SET dither=excluded.dither")
    batch = []
    for id_, v in imap(_job, [(r["id"], r["p"]) for r in rows], chunksize=16):
        batch.append((id_, v))
        if len(batch) >= commit_every:      # buffered, for outliers.run's reason:
            db.executemany(sql, batch)      # holding the write lock across the
            db.commit()                     # pool's wait is `database is locked`
            batch.clear()                   # in the other lane and the scraper.
        yield id_, v
    if batch:
        db.executemany(sql, batch)
        db.commit()
