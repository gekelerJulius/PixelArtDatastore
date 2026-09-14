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

import numpy as np
from PIL import Image

from . import dupes
from .db import commit_retry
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

    Returns the ids it signed, not a count: `attach` needs exactly those rows
    and re-deriving them from the table would be a second scan.

    Threaded because it is pure decode: 1.0 ms an image over 8 workers on this
    corpus, so 694k rows is about 12 minutes and the whole thing fits between
    two chunks of anything else.
    """
    sql = (PENDING + f" ORDER BY {dupes.last('images.path')}"
           + (f" LIMIT {int(limit)}" if limit else ""))
    rows = db.execute(sql).fetchall()
    done, signed = 0, []
    buf = []

    def one(r):
        try:
            return r[0], signature(r[1])
        except Exception:
            return r[0], ("", "", 0)

    for id_, (pix, shape, n) in tmap(one, rows, workers=6):
        buf.append((pix, shape, id_))
        signed.append(id_)
        if len(buf) >= CHUNK:
            done += _flush(db, buf)
            buf = []
            if progress:
                progress(done)
    done += _flush(db, buf)
    if progress:
        progress(done)
    return signed


def _flush(db, buf):
    commit_retry(db, lambda: db.executemany(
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
# ...and ahead of all of it, a member `attrs` has already answered. The order
# below picks the *best* member to describe a family by; this picks the one
# that costs nothing. It only ever fires on a family that formed after the
# fact - a restored recolour landing beside the row that outlived it - where
# electing the newcomer would discard 0.96s and then pay it again for the same
# facets.
REP_ORDER = (
    " ORDER BY (style IS NOT NULL) DESC,"
    " (artist_text IS NOT NULL AND artist_text <> '') DESC,"
    " coalesce((SELECT max(cos) FROM align a WHERE a.image_id = images.id), -2) DESC,"
    " coalesce(native_w * native_h, width * height) DESC,"
    " coalesce(true_colors, n_colors) DESC, id ASC")

# What "this row's facets are somebody else's job" looks like in a pending
# query. `attrs` is 0.96s a call and its answer is mostly colour-independent,
# so paying it per recolour buys a duplicate. Written as a clause rather than
# a column so nothing has to be recomputed when a family changes, and so the
# stage stays a query over the columns it writes.
def not_inherited(alias="i"):
    # unsigned is not the same as "in no family": a row nobody has hashed yet
    # may well be a recolour, and letting it through buys the duplicate the
    # whole mechanism exists to avoid. It cannot starve the stage - `sign` is
    # cheaper, so the scheduler runs it first, and its precondition
    # (`clean_path IS NOT NULL`) is one every caller of this clause already has.
    return (f"({alias}.shape_sha IS NOT NULL AND ({alias}.variant_id IS NULL"
            f" OR {alias}.id = (SELECT g.rep FROM groups g"
            f"                   WHERE g.id = {alias}.variant_id)))")


def member(alias="i"):
    """Rows that inherit rather than earn their facets - `not_inherited`'s
    complement, and *not* its negation: `NOT not_inherited()` also returns the
    unsigned, which are "no family yet", not "a member of one".
    """
    return (f"({alias}.variant_id IS NOT NULL AND {alias}.id <>"
            f" (SELECT g.rep FROM groups g WHERE g.id = {alias}.variant_id))")


def group(db, progress=None):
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

        commit_retry(db, reset)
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
            # by signature, not by variant_id: nothing indexes variant_id, so
            # the obvious form is a full scan of 694k rows *per family* - and
            # REP_ORDER's `max(cos)` subquery is then a correlated lookup into
            # align for every one of them. Measured 2026-09-03: 999ms against
            # 0.4ms, which is 5.25h of the pass against 8s (docs/measured/README.md
            # § 13c). The rows are the same set - the UPDATE above just wrote
            # this gid onto exactly the rows with this signature.
            rep = db.execute(f"SELECT id FROM images WHERE {col}=? AND variant_id=?"
                             f"{REP_ORDER} LIMIT 1", (sha, gid)).fetchone()
            db.execute("UPDATE groups SET rep=? WHERE id=?", (rep[0], gid))

        # per batch, not per pass: four writers share this file, and 5,219
        # families in one transaction holds the write lock for all of them
        for k in range(0, len(fams), 200):
            batch = fams[k:k + 200]
            commit_retry(db, lambda b=batch: [one(sha, n) for sha, n in b])
            if progress:
                progress(kind, k + len(batch), len(fams))
        out[kind] = len(fams)
    return out


def attach(db, ids):
    """Put freshly signed rows into their family. Returns how many joined one.

    `group()` is the corpus-wide form and it resets both relations, which is a
    full-table rewrite; running it per 256-row chunk is not a smaller version
    of the same thing. The incremental case is small enough to do exactly: a
    new row either matches a family that already exists, or it matches loose
    rows that were waiting for a second member, or it is alone.

    The representative does not move when a member arrives. `REP_ORDER` might
    well rank the newcomer first, but the old rep has already been through
    `attrs` - 0.96s that re-representing the family would discard and then pay
    again for the same answer. Only a `--group` rebuild re-picks.

    One row per transaction, retried: this runs in the pipeline lane beside the
    captioner and the scraper, and a pass that dies on a busy file is not
    resumable in the way the rest of this file is.
    """
    joined = 0
    for id_ in ids:
        joined += commit_retry(db, lambda i=id_: _attach_one(db, i)) or 0
    return joined


def _attach_one(db, id_):
    """One row into its family, if it has one. Returns 0 or 1."""
    for kind, col in (("copy", "pix_sha"), ("variant", "shape_sha")):
        r = db.execute(
            f"SELECT {col} FROM images WHERE id=? AND variant_id IS NULL"
            f" AND {col} IS NOT NULL AND {col} <> ''"
            f" AND coalesce(true_colors, n_colors) > 1", (id_,)).fetchone()
        if not r:
            continue           # already claimed - copies are the finer relation
        sha = r[0]
        gid = db.execute(
            "SELECT i.variant_id FROM images i JOIN groups g"
            f"  ON g.id = i.variant_id AND g.kind = ? WHERE i.{col} = ? LIMIT 1",
            (kind, sha)).fetchone()
        if gid:
            db.execute("UPDATE images SET variant_id=? WHERE id=?", (gid[0], id_))
            db.execute("UPDATE groups SET size = size + 1 WHERE id=?", (gid[0],))
            return 1
        # no family yet: one forms only if some other loose row shares the
        # signature. A single unmatched image is not a group of one.
        loose = db.execute(
            f"SELECT count(*) FROM images WHERE {col}=? AND variant_id IS NULL"
            f" AND coalesce(true_colors, n_colors) > 1", (sha,)).fetchone()[0]
        if loose < 2:
            continue
        g = db.execute("INSERT INTO groups (kind, size) VALUES (?,?)",
                       (kind, loose)).lastrowid
        db.execute(f"UPDATE images SET variant_id=? WHERE {col}=?"
                   f" AND variant_id IS NULL"
                   f" AND coalesce(true_colors, n_colors) > 1", (g, sha))
        rep = db.execute(f"SELECT id FROM images WHERE {col}=? AND variant_id=?"
                         f"{REP_ORDER} LIMIT 1", (sha, g)).fetchone()   # see group()
        db.execute("UPDATE groups SET rep=? WHERE id=?", (rep[0], g))
        return 1
    return 0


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
    commit_retry(db, lambda: db.executemany(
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


def _signed(path):
    try:
        return signature(path)
    except Exception:           # unreadable now: it cannot have a family either
        return None


def rejected_families(db, likes, apply=False):
    """The live recolours of images already rejected under any reason LIKE one
    of `likes`.

    `ingest.retire_family` takes a reject's recolours from 2026-09-13 on; this
    is the same rule over the rejects made before it. Two invocations, as
    `suspects.retire_fires`: the dry run returns and writes (id, reason, reject
    path) rows to `<store>/recolours.tsv`, and `apply` retires exactly those ids
    still live and still not kept by a person - it can subtract, never add.

    Exact recolours only. The shade-merging kind is found through a reject's
    `dupes` rows, and `retire` deleted those. And a reject's *original* file is
    what gets signed, where a live row's `shape_sha` is of its cleaned one, so
    a family whose files `clean` rescaled is missed: an undercount, never a
    wrong member.
    """
    from . import db as dbmod
    from .ingest import retire

    out = dbmod.STORE / "recolours.tsv"
    kept = ("SELECT 1 FROM verdicts WHERE image_id = ? AND ok = 1"
            " AND model LIKE 'reject%'")
    if apply:
        n = 0
        for line in out.read_text().splitlines():
            i, reason, path = line.split("\t")
            row = db.execute("SELECT * FROM images WHERE id = ?", (int(i),)).fetchone()
            if row is None or db.execute(kept, (int(i),)).fetchone():
                continue
            retire(db, row, f"{reason}: recolour of {path}")
            n += 1
            if n % 500 == 0:
                print(f"\r  retired {n:,}", end="", flush=True)
        print()
        return n
    rejects = db.execute(
        f"SELECT path, reason FROM rejects WHERE ({' OR '.join(['reason LIKE ?'] * len(likes))})"
        " AND reason NOT LIKE '%: recolour of %'", list(likes)).fetchall()
    shapes = {}
    for k, ((path, reason), sig) in enumerate(zip(rejects, tmap(_signed, [p for p, _ in rejects]))):
        if sig and sig[1] and sig[2] > 1:
            shapes.setdefault(sig[1], (reason, path))
        if k % 2000 == 0:
            print(f"\r  signed {k:,}/{len(rejects):,} rejects", end="", flush=True)
    print()
    rows = [(i, *shapes[s]) for i, s in db.execute(
                "SELECT id, shape_sha FROM images WHERE shape_sha <> ''"
                " AND coalesce(true_colors, n_colors) > 1")
            if s in shapes and not db.execute(kept, (i,)).fetchone()]
    out.write_text("".join(f"{i}\t{r}\t{p}\n" for i, r, p in rows))
    return rows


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
