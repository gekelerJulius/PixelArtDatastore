"""Which published palette an image's colours sit inside (entry 58).

The metric is nearest-colour RGB Euclidean distance: a palette contains a colour
when one of its entries is within `TOL` of it, and an image is assigned a palette
when `THRESH` of its colours are inside that one. `probes/palette_match.py`
measured the two numbers that pick `TOL`: the share of the gated corpus that
qualifies at each tolerance, and the share of the colour cube each palette
covers at it. A 64-colour palette covers 64.6% of the cube at 48, so a match
rate at that tolerance is the grid, not a population; at 12 the biggest palette
covers 2.5% and the corpus rate is 3.05% [0.0259, 0.0356] over 4,990 uniform
gated rows.

Partial-alpha colours are counted in the denominator and never matched: they are
anti-aliased edges, and no published palette has an entry for them.
"""
import math

import numpy as np

from . import db as dbmod
from . import palettes
from . import pg

ATTR, SOURCE = "palette", "palette"

# Nearest-colour distance that counts as the same colour. `clean.merge_distance`
# fits JPEG damage as ~10 at q95 and ~30 at q50, clipped to [6, 48]
# (docs/measured/pipeline.md § 14by): 12 sits at the q95 end, where the cleaned
# half of the corpus is. Below it the rate collapses (1.14% at 6), above it the
# big palettes start matching everything.
TOL = 12.0
THRESH = 0.9

# The colour-count band `features.true_palette` is defined on.
TRUE_MAX = 32


def pack():
    """Every published palette as one (K,3) array plus each entry's palette index.

    One distance matrix per row over all K entries, then a per-palette count, is
    cheaper than one matrix per palette and gives the same answer.
    """
    names = list(palettes.PALETTES)
    arr, lab = [], []
    for i, name in enumerate(names):
        arr.append(palettes.rgb(name))
        lab.append(np.full(len(palettes.PALETTES[name]), i, np.int16))
    return np.concatenate(arr), np.concatenate(lab), names


def colours(src) -> tuple[np.ndarray, int]:
    """(the solid colours as (n,3) float32, the partial-alpha colour count).

    `src` is a `palette` / `true_palette` array of #RRGGBBAA.
    """
    if not src:
        return np.zeros((0, 3), np.float32), 0
    solid, soft = [], 0
    for h in src:
        a = int(h[7:9], 16)
        if a == 0:
            continue                      # transparent: not a colour
        if a < 255:
            soft += 1                     # an anti-aliased edge, not a palette entry
            continue
        solid.append((int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)))
    return np.array(solid, np.float32).reshape(-1, 3), soft


def counts(cols: np.ndarray, pal: np.ndarray, lab: np.ndarray, tol2: float) -> np.ndarray:
    """Per-palette count of `cols` inside that palette at this squared tolerance.

    One distance matrix over all K entries, then a per-palette count, is cheaper
    than one matrix per palette and gives the same answer.
    """
    inside = ((cols[:, None, :] - pal[None, :, :]) ** 2).sum(-1) <= tol2
    c = np.zeros(int(lab.max()) + 1, np.int32)
    for p in range(len(c)):
        c[p] = (inside & (lab == p)).sum(1).sum()
    return c


def best(cols: np.ndarray, soft: int, pal: np.ndarray, lab: np.ndarray,
         tol2: float = TOL ** 2, thresh: float = THRESH):
    """(palette index, share of its colours inside it) for the palette holding the
    most of `cols`, or None when no palette holds `thresh` of the row's colours.

    The denominator is `len(cols) + soft`: partial-alpha colours are counted, not
    matched, so an anti-aliased image has to clear the threshold on its solid
    colours alone against a denominator that includes them.
    """
    n = len(cols) + soft
    if n == 0:
        return None
    c = counts(cols, pal, lab, tol2)
    j = int(c.argmax())
    if c[j] < math.ceil(thresh * n):
        return None
    return j, c[j] / n



def pick(true_colors, true_palette, stored):
    """The colour set a row should be matched against.

    `true_palette` when it is complete - `true_colors <= TRUE_MAX`, so the
    stored array is the whole cleaned palette - and `palette` otherwise:
    `true_palette` is `np.unique`'s sorted output truncated at 32, so on a
    4,852-colour row its entries are the 32 *darkest* colours in the file, not
    the colours the artwork is made of.
    """
    return true_palette if true_colors is not None and true_colors <= TRUE_MAX else stored

def of_row(true_colors, true_palette, stored, pal, lab, names):
    """(palette name, share) for one row's stored colour set, or None."""
    cols, soft = colours(pick(true_colors, true_palette, stored))
    got = best(cols, soft, pal, lab)
    return (names[got[0]], got[1]) if got else None


def run(db, limit=None, where="true", batch=2000, redo=False):
    """Tag every gated live image that has no palette tag. Yields (done, total).

    A numpy pass over the stored colour set, no card: 1,615 rows/s measured over
    4,990 rows (probes/palette_match.py), so the corpus's 7.9M live images is
    ~1.4 h on one core.

    Keyset by `id`, a batch per commit: the colour arrays are JSONB, so a
    `fetchall()` over the whole pending set would hold ~800 MB. The pending set
    is `clean_path IS NOT NULL AND palette_at IS NULL`, stamped for every row
    the pass scans - not an anti-join on `image_facts`, because three quarters
    of the gated corpus matches no published palette and an anti-join would
    re-scan those rows on every run. `clean_path` is in the predicate because
    an uncleaned row is matched on the raw `palette` and stamped for good.
    `total` is the gated pool: counting it with the predicate is a second pass
    for a number that only progress needs.
    """
    pal, lab, names = pack()
    gate = f"state = 'live' AND {pg.gate_sql()} AND ({where})"
    todo = "clean_path IS NOT NULL AND palette_at IS NULL" if not redo else "clean_path IS NOT NULL"
    total = db.execute(f"SELECT count(*) FROM images WHERE {gate}").fetchone()[0]
    last, done = 0, 0
    while True:
        ids = [r[0] for r in db.execute(
            f"SELECT id FROM images WHERE {gate} AND {todo} AND id > ?"
            " ORDER BY id LIMIT ?", (last, batch)).fetchall()]
        if not ids:
            break
        now = dbmod.utcnow()
        out = []
        for r in db.execute(
                "SELECT i.id, i.true_colors, s.true_palette, s.palette"
                " FROM images i JOIN image_side s ON s.image_id = i.id"
                " WHERE i.id = ANY(?)", (ids,)).fetchall():
            got = of_row(r["true_colors"], r["true_palette"], r["palette"], pal, lab, names)
            if got:
                out.append((r["id"], ATTR, SOURCE, got[0], round(got[1], 4), now))
        # a re-scan replaces its own claims, as `author` does: a row that
        # stops matching must not keep a fact its last scan did not earn.
        db.execute("DELETE FROM image_facts WHERE source = ? AND image_id = ANY(?)",
                   (SOURCE, ids))
        db.executemany(pg.FACT, out)
        db.execute("UPDATE images SET palette_at = ? WHERE id = ANY(?)", (now, ids))
        db.commit()
        last, done = ids[-1], done + len(ids)
        yield done, total
        if limit and done >= limit:
            break
