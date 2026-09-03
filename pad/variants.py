"""Recolours and copies, decided exactly rather than by a threshold.

The duplicate cosine cannot answer this. Measured over the 3,000 strongest
surviving pairs: copies, recolours, animation frames and different-sprites-from
-the-same-pack all sit at cos p50 0.98980 and p10 0.98964 - identical to five
places. No value of `dupes.VETO` separates them, because SigLIP2 is answering
"is this the same kind of picture", which they all are.

Two of the four cases have an exact test instead, and it is not a heuristic:

  copy      the pixels are equal.
  recolour  there is a map from A's palette to B's that carries every pixel of
            A onto B. That is what "the same drawing in different colours"
            *means*, so the test is the definition rather than a proxy for it.

The injective case needs no pair at all. Replace every pixel by the rank of its
colour in *first appearance* order and a palette bijection cancels out, so two
images are a recolour iff those index images are equal - one hash per image,
and `GROUP BY` finds every recolour family in the corpus, including the ones no
perceptual hash ever proposed. First appearance and not sorted order: a
bijection does not preserve the ordering of the colour values themselves.

`relation()` is the pairwise form, and it catches the rest: a recolour that
merges two shades into one is a function but not a bijection, so it has no
canonical form to hash and only a comparison can see it. That is 4% of the
band - worth having, not worth a second corpus-wide pass.

What is left after both - one image where a limb moved, a blink frame, a
different sprite drawn in the same style - has no exact test and no threshold
either. The fraction of pixels that differ decays smoothly from 0 to 1 with no
valley to cut at: 2% is a different hairstyle and 80% is both a walk cycle and
a different character. Those go to /dupes for a person to name.

Nothing here retires anything. A recolour of a sword is a second (image,
facets) pair with a different answer to the colour half of what `attrs`
conditions on, and the best positive pair the embedder fine-tune will ever get
- same content, maximal low-level difference, no labelling cost. The
over-weighting it causes is a sampling problem (draw one member per group per
epoch), which is fixable, rather than a storage problem, which after a
retirement is not.
"""
import hashlib
import time

import numpy as np
from PIL import Image

from .util import tmap

# how many images one pass holds before committing. The signatures are 64 bytes
# a row, so this is about the transaction, not about memory: four writers share
# the file (CLAUDE.md), so no pass may hold a long one.
CHUNK = 2000


def signature(path):
    """(pix_sha, shape_sha, n_colours) for one image.

    Equal pix_sha means the pixels are equal; equal shape_sha means equal up to
    a palette bijection, i.e. a copy or a recolour.
    """
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGBA"))
    flat = a.reshape(-1, 4).view(np.uint32).ravel()
    vals, first, inv = np.unique(flat, return_index=True, return_inverse=True)
    rank = np.empty(len(vals), np.uint32)
    rank[np.argsort(first)] = np.arange(len(vals), dtype=np.uint32)
    dims = f"{a.shape[0]}x{a.shape[1]}:".encode()
    # a single flat colour has no shape: its index image is constant, so every
    # flat tile of that size hashes the same and 79 unrelated 64x64 squares
    # came out as one "recolour family". True by the definition - a red square
    # is a recolour of a blue one - and useless, so it gets no shape at all.
    # 0.58% of this corpus, nearly all of it opengameart tiles that `clean`
    # reduced to one colour.
    shape = ("" if len(vals) < 2 else
             hashlib.sha256(dims + rank[inv].astype(np.uint32).tobytes()).hexdigest()[:32])
    return (hashlib.sha256(dims + flat.tobytes()).hexdigest()[:32], shape, len(vals))


PENDING = ("SELECT id, coalesce(clean_path, path) FROM images"
           " WHERE shape_sha IS NULL AND clean_path IS NOT NULL")


def fill(db, limit=None, progress=None):
    """Compute the two signatures for every image that has none. Resumable.

    Pending is `shape_sha IS NULL`, a query over the column it writes, so a
    kill costs the chunk in flight. An image whose file will not decode gets
    the empty string rather than staying NULL: a row that can never be computed
    has to leave the pending set or it is re-read on every pass forever
    (CLAUDE.md), and "" is distinguishable from a real hash by every consumer
    here, all of which join on equality.

    Threaded because it is pure decode: 1.0 ms an image over 8 workers on this
    corpus, so 694k rows is about 12 minutes and the whole thing fits between
    two chunks of anything else.
    """
    sql = PENDING + (f" LIMIT {int(limit)}" if limit else "")
    rows = db.execute(sql).fetchall()
    done = 0
    buf = []

    def one(r):
        try:
            return r[0], signature(r[1])
        except Exception:
            return r[0], ("", "", 0)

    for id_, (pix, shape, n) in tmap(one, rows, workers=6):
        buf.append((pix, shape, id_))
        if len(buf) >= CHUNK:
            done += _flush(db, buf)
            buf = []
            if progress:
                progress(done)
    done += _flush(db, buf)
    if progress:
        progress(done)
    return done


def _commit(db, write, tries=5):
    """Run one write and commit it, retried on a busy file.

    `busy_timeout` covers a writer waiting on a writer, but not one waiting on
    a schema change: a migration takes the exclusive lock and `CREATE INDEX`
    over 694k rows holds it well past the timeout. Every pass here is
    resumable, so the retry is not correctness - it is not having to restart
    twenty minutes of CPU because something else connected.
    """
    import sqlite3
    for attempt in range(tries):
        try:
            write()
            db.commit()
            return
        except sqlite3.OperationalError:
            if attempt == tries - 1:
                raise
            db.rollback()
            time.sleep(2 ** attempt)


def _flush(db, buf):
    _commit(db, lambda: db.executemany(
        "UPDATE images SET pix_sha=?, shape_sha=? WHERE id=?", buf))
    return len(buf)


# The facets a recolour provably shares with its family, and the ones it does
# not. The split is not a judgement call: these are the columns a palette
# cannot change. `time_of_day`, `mood` and `setting` are exactly the ones it
# can - a blue recolour reads as night - so a member is left with NULL there
# rather than a guess. Read through the `image_facets` view, never copied.
SHARED = ("style", "medium", "perspective", "objects", "characters",
          "items", "scenery")

# Which member the expensive stages run on. Ordered by what makes its answer
# the best one to inherit: the artist's own words are the source `attrs` ranks
# above every captioner, then how well anything said about it matches the
# image, then the most pixels and the most colours (a degraded member is the
# wrong one to describe the family by), and finally the id so the choice is
# deterministic and a re-run does not move it.
REP_ORDER = (
    " ORDER BY (artist_text IS NOT NULL AND artist_text <> '') DESC,"
    " coalesce((SELECT max(cos) FROM align a WHERE a.image_id = images.id), -2) DESC,"
    " coalesce(native_w * native_h, width * height) DESC,"
    " coalesce(true_colors, n_colors) DESC, id ASC")

# What "this row's facets are somebody else's job" looks like in a pending
# query. `attrs` is 8.4s a call and its answer is mostly colour-independent,
# so paying it per recolour buys a duplicate. Written as a clause rather than
# a column so nothing has to be recomputed when a family changes, and so the
# stage stays a query over the columns it writes.
def not_inherited(alias="i"):
    return (f"({alias}.variant_id IS NULL OR {alias}.id ="
            f" (SELECT g.rep FROM groups g WHERE g.id = {alias}.variant_id))")


def group(db):
    """Turn equal signatures into `groups` rows. Returns {kind: n_groups}.

    Two equivalence relations, both exact, so this is a GROUP BY rather than a
    walk over `dupes` - which also means it finds families no perceptual hash
    proposed. Copies are the finer relation, so they are written first and the
    recolour pass only claims images a copy group did not.

    `variant_id`, not `group_id`: a cell cut from a sprite sheet already
    belongs to that sheet's group, and it can be a recolour of another sheet's
    cell at the same time. One column per relation, or the two overwrite each
    other.
    """
    out = {}
    for kind, col in (("copy", "pix_sha"), ("variant", "shape_sha")):
        def reset():
            # variant_id is cleared for this kind only, so a re-run of one pass
            # does not drop the other's memberships. Cleared before the delete,
            # or there is no way left to find the rows that pointed at it.
            db.execute("UPDATE images SET variant_id=NULL WHERE variant_id IN"
                       " (SELECT id FROM groups WHERE kind=?)", (kind,))
            db.execute("DELETE FROM groups WHERE kind=?", (kind,))

        _commit(db, reset)
        # the flat-colour guard again, from the stored colour count rather than
        # from the signature: `signature` only refuses a shape for rows signed
        # after it learned to, and this must hold for the ones already written
        # without re-reading 694k files to fix them.
        fams = db.execute(
            f"SELECT {col}, count(*) n FROM images WHERE {col} IS NOT NULL"
            f" AND {col} <> '' AND variant_id IS NULL"
            f" AND coalesce(true_colors, n_colors) > 1"
            f" GROUP BY 1 HAVING n > 1 ORDER BY n DESC").fetchall()
        def one(sha, n):
            gid = db.execute("INSERT INTO groups (kind, size) VALUES (?,?)",
                             (kind, n)).lastrowid
            db.execute(f"UPDATE images SET variant_id=? WHERE {col}=?"
                       f" AND variant_id IS NULL"
                       f" AND coalesce(true_colors, n_colors) > 1", (gid, sha))
            rep = db.execute(f"SELECT id FROM images WHERE variant_id=?{REP_ORDER}"
                             " LIMIT 1", (gid,)).fetchone()
            db.execute("UPDATE groups SET rep=? WHERE id=?", (rep[0], gid))

        # per batch, not per pass: four writers share this file, and 5,219
        # families in one transaction holds the write lock for all of them
        for k in range(0, len(fams), 200):
            batch = fams[k:k + 200]
            _commit(db, lambda b=batch: [one(sha, n) for sha, n in b])
        out[kind] = len(fams)
    return out


def parts(paths):
    """The palette split into parts, from what a recolour family varies.

    A recolour tells you which pixels belong together: colours that change as
    a set across the family are a part, and the ones that never change are the
    outline and background. So a family of hair/skin/armour variants is a
    segmentation of the drawing, exact and free, with no annotation and no
    model - the thing the retirement rule was throwing away.

    `paths` is the family with its representative first. Returns one dict per
    part: the representative's colours in it, how many pixels they cover, and
    which members it varies in. Derived on demand rather than stored: it is
    one pass over files that are already on disk, and nothing consumes it yet.
    """
    ims = []
    for path in paths:
        with Image.open(path) as im:
            ims.append(np.asarray(im.convert("RGBA")).reshape(-1, 4)
                       .view(np.uint32).ravel())
    rep, rest = ims[0], ims[1:]
    vals, first, inv = np.unique(rep, return_index=True, return_inverse=True)
    # the colour each of the representative's colours becomes in each member,
    # taken at the first pixel that uses it - the map is a function, so one
    # sample decides it
    pattern = {}
    for c, at in zip(vals, first):
        key = tuple(bool(other[at] != c) for other in rest)
        pattern.setdefault(key, []).append(c)
    counts = np.bincount(inv, minlength=len(vals))
    order = {int(c): i for i, c in enumerate(vals)}
    out = []
    for key, cols in pattern.items():
        out.append({
            "colours": ["#%02x%02x%02x%02x" % tuple(
                int(c).to_bytes(4, "little")) for c in cols],
            "pixels": int(sum(counts[order[int(c)]] for c in cols)),
            "varies_in": [i for i, changed in enumerate(key) if changed],
        })
    # the largest part first: the constant one (outline plus background) is
    # usually it, and it is the least interesting
    return sorted(out, key=lambda p: -p["pixels"])


def _unscale(A, B):
    """Undo an integer nearest-neighbour upscale, or (None, None).

    Half this corpus arrives as a sprite blown up 4x or 8x for a screenshot, so
    "the same drawing at two sizes" is the single commonest way a pair has
    different canvases. Taking every nth pixel is the exact inverse of a
    nearest upscale, so a match after it is still a proof; anything else (a
    resample, a crop, a different aspect) fails the ratio test and is left
    alone, which is what `clean`'s native-grid detection is for.
    """
    (ha, wa), (hb, wb) = A.shape[:2], B.shape[:2]
    if ha * wb != hb * wa:                       # a different aspect ratio
        return None, None
    big, small = (A, B) if ha > hb else (B, A)
    k = max(ha, hb) // min(ha, hb)
    if k < 2 or big.shape[0] != small.shape[0] * k or big.shape[1] != small.shape[1] * k:
        return None, None
    return small, big[::k, ::k]


# `duplicate of ` is 13 characters; the keeper's id follows it.
DUPE_REASON = "duplicate of %"
AUDIT_PENDING = (
    "SELECT r.path, i.path FROM rejects r JOIN images i"
    "   ON i.id = CAST(substr(r.reason, 14) AS INTEGER)"
    f" WHERE r.reason LIKE '{DUPE_REASON}' AND r.relation IS NULL")


def audit(db, limit=None, progress=None):
    """Say what each retired duplicate actually was, against the row that kept it.

    `pad dupes --apply` decided this with a cosine that cannot tell a copy from
    a recolour from a different sprite (see the module docstring), so the only
    way to know what the rule took is to look at the files - which are all
    still on disk, because nothing here is ever deleted. Resumable on
    `rejects.relation`, and pure CPU.

    A keeper that has itself since been retired leaves its row unjoinable and
    therefore unauditable; those keep a NULL and are reported as a count rather
    than being guessed at.
    """
    sql = AUDIT_PENDING + (f" LIMIT {int(limit)}" if limit else "")
    rows = db.execute(sql).fetchall()
    buf, done = [], 0

    def one(r):
        kind, dpix, _ = relation(r[1], r[0])
        # the undecided half is recorded as what it is - a pair no test can
        # name - with the number /pairs orders it by, rather than as a guess
        return r[0], kind or (f"moved {dpix:.3f}" if dpix is not None else "")

    for path, kind in tmap(one, rows, workers=6):
        buf.append((kind, path))
        if len(buf) >= CHUNK:
            done += _flush_rejects(db, buf)
            buf = []
            if progress:
                progress(done)
    done += _flush_rejects(db, buf)
    if progress:
        progress(done)
    return done


def _flush_rejects(db, buf):
    _commit(db, lambda: db.executemany(
        "UPDATE rejects SET relation=? WHERE path=?", buf))
    return len(buf)


def audit_summary(db):
    """[(class, n)] over the retired duplicates, commonest first.

    NULL is two different things and they must not be reported as one: a row
    the pass has not reached yet, and a row whose keeper has itself since been
    retired, which cannot be audited at all because there is nothing left to
    compare it with.
    """
    rows = [(r[0], r[1]) for r in db.execute(
        "SELECT CASE WHEN relation = '' THEN 'unreadable now'"
        "            WHEN relation LIKE 'moved%' THEN 'no exact answer'"
        "            ELSE relation END k, count(*)"
        f" FROM rejects WHERE reason LIKE '{DUPE_REASON}'"
        " AND relation IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")]
    pending = db.execute(f"SELECT count(*) FROM ({AUDIT_PENDING})").fetchone()[0]
    null = db.execute("SELECT count(*) FROM rejects WHERE reason LIKE"
                      f" '{DUPE_REASON}' AND relation IS NULL").fetchone()[0]
    return rows + [("not audited yet", pending),
                   ("unauditable: the keeper was itself retired", null - pending)]


def relation(pa, pb):
    """The exact relation between two image files, or None when there is none.

    ('copy'|'recolour'|'recolour-merged', 0.0, 0.0) when it can be proved, and
    (None, pixels_changed, silhouette_changed) when it cannot - the two
    fractions being what /dupes orders the undecided by. A different canvas is
    ('different canvas', None, None): it may still be a rescaled copy, which is
    a question about the native grid rather than about the colours, and `clean`
    is what answers that.
    """
    try:
        with Image.open(pa) as im:
            A = np.asarray(im.convert("RGBA"))
        with Image.open(pb) as im:
            B = np.asarray(im.convert("RGBA"))
    except Exception:
        return None, None, None
    if A.shape != B.shape:
        A, B = _unscale(A, B)
        if A is None:
            return "different canvas", None, None
    fa = A.reshape(-1, 4).view(np.uint32).ravel()
    fb = B.reshape(-1, 4).view(np.uint32).ravel()
    if np.array_equal(fa, fb):
        return "copy", 0.0, 0.0
    # is the colour map a function? Sort A's pixels, and every run of one
    # colour must carry a single colour of B. Injective or not: a recolour that
    # merged two shades is still one drawing in different colours.
    order = np.argsort(fa, kind="stable")
    fa_s, fb_s = fa[order], fb[order]
    starts = np.r_[True, fa_s[1:] != fa_s[:-1]]
    if np.all(fb_s == fb_s[starts][np.cumsum(starts) - 1]):
        kind = ("recolour" if len(np.unique(fb_s[starts])) == starts.sum()
                else "recolour-merged")
        return kind, 0.0, 0.0
    return None, float((fa != fb).mean()), float((A[..., 3] != B[..., 3]).mean())
