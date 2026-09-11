"""Is this image anti-aliased? The fraction of pixels that are a *mixture*.

`edges` is the one asked facet with no instrument at all: every learned probe
sat on its majority (0.725 against 0.745, docs/measured/attributes.md § 14ab) and the free
columns are weak - `n_colors` AUC 0.681, `true_colors` 0.583, `edge_density`
0.657, `colorfulness` 0.466. Asking the label's own question instead reads
**AUC 0.796** on the 76 non-`unclear` answers (§ 14al).

The question is: does this pixel's colour sit on the segment between its two
opposite neighbours' colours, without equalling either? That is what an
anti-aliased edge *is*. It is the exact complement of `dither.py`, which fakes
the same intermediate tone out of two **pure** pixels - so the two footprints
are opposites and not variants, and a dithered image should score low here.

The signal is asymmetric and the negative tail is the useful one: `<= 0.0033`
is **hard pixels at 0.957 [0.781, 0.999] over coverage 0.30**, while the
positive tail is only 0.688 [0.413, 0.890] at coverage 0.21. Zero blend pixels
*proves* there is no anti-aliasing; many blend pixels are also a gradient, a
soft shadow or a resaved JPEG. So it ships as a `hard pixels` certifier and as
the order for `/label?q=edges`, not as an `anti-aliased` token.

Not a tuned number: over a 54-point grid of the four constants below it reads
0.763-0.807, and `OFF` was picked as the setting that beat 30 at every one of
the other 17 combinations rather than by the AUC it produced.
"""
import numpy as np
from PIL import Image

from . import dupes
from .util import imap

# t along the segment: a mixture, not one of the two endpoints repeated.
LO, HI = 0.15, 0.85
# |dRGB|_2^2 between the two neighbours. Below this they are the same colour and
# every pixel between them is noise, not an edge.
STEP = 400
# |dRGB|_1 off the segment. The pixel has to be on the line between the two, not
# merely somewhere in the box they span.
OFF = 15
FAILED = -1.0     # dither.FAILED's reason: a row that fails has to leave the
                  # pending set, and 0.0 is a real answer here (hard pixels).
MAX_SIDE = 512    # a local property, so a 4000px sheet is read small. 104.5
                  # img/s measured at this cap, which is 2.8h corpus-wide.


def score(path):
    """Fraction of pixels lying between their two opposite neighbours."""
    im = Image.open(path).convert("RGB")
    if max(im.size) > MAX_SIDE:
        f = MAX_SIDE / max(im.size)
        im = im.resize((max(4, int(im.width * f)), max(4, int(im.height * f))),
                       Image.NEAREST)
    a = np.asarray(im, np.int16)
    if min(a.shape[:2]) < 3:
        return 0.0
    out = 0.0
    # rows and columns, and the *max* of the two: a horizontal edge is
    # anti-aliased down its columns and flat along its rows, so the mean of the
    # two axes halves every real answer.
    for x in (a, a.transpose(1, 0, 2)):
        if x.shape[1] < 3:
            continue
        l, c, r = x[:, :-2], x[:, 1:-1], x[:, 2:]
        d = (r - l).astype(np.float32)
        n = (d * d).sum(-1)
        t = np.where(n > 0, ((c - l) * d).sum(-1) / np.maximum(n, 1e-6), 0.0)
        off = np.abs(c - (l + t[..., None] * d)).sum(-1)
        out = max(out, float(((t > LO) & (t < HI) & (n > STEP) & (off < OFF)).mean()))
    return out


# one predicate, read by the scheduler and by run() below - dither.py's reason.
WHERE = ("clean_path IS NOT NULL AND NOT EXISTS"
         " (SELECT 1 FROM stats s WHERE s.image_id = i.id AND s.aa IS NOT NULL)")
PENDING = "SELECT id FROM images i WHERE " + WHERE


def _job(args):
    id_, path = args
    try:
        return id_, score(path)
    except Exception:
        return id_, FAILED


def run(db, limit=None, commit_every=256):
    """Score every image with no `stats.aa` yet. Resumable; yields (id, v)."""
    rows = db.execute(
        "SELECT id, COALESCE(clean_path, path) p FROM images i WHERE " + WHERE
        + f" ORDER BY {dupes.last()}"
        + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    # upsert, not REPLACE: `stats` holds thirteen other measured columns here.
    sql = ("INSERT INTO stats (image_id, aa) VALUES (?,?)"
           " ON CONFLICT(image_id) DO UPDATE SET aa=excluded.aa")
    batch = []
    for id_, v in imap(_job, [(r["id"], r["p"]) for r in rows], chunksize=16):
        batch.append((id_, v))
        if len(batch) >= commit_every:
            db.executemany(sql, batch)
            db.commit()
            batch.clear()
        yield id_, v
    if batch:
        db.executemany(sql, batch)
        db.commit()
