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
import functools
import hashlib
import os
import re

import numpy as np
from PIL import Image

from . import dupes, pg
from .db import commit_retry
from .util import imap, tmap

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
        return signature_of(np.asarray(im.convert("RGBA")))


def signature_of(a):
    """`signature` of an RGBA uint8 array already in memory - `clean` signs the
    pixels it just wrote rather than decoding them again (clean.run)."""
    flat = np.ascontiguousarray(a).reshape(-1, 4).view(np.uint32).ravel()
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


PENDING = ("SELECT id, coalesce(clean_path, path) FROM images i"
           f" WHERE {pg.pending('sign')}")

# "in no family of either kind". `variant_id` was a column, beside `group_id`,
# because a cell cut from a sheet already belongs to that sheet and can be a
# recolour of another cell at the same time - one column per relation, or the
# two overwrite each other. `membership` says that without the arbitrary limit
# of two, and this is the predicate the column was.
LOOSE = ("NOT EXISTS (SELECT 1 FROM membership m JOIN groups g"
         " ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"
         " WHERE m.image_id = {})")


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
    rows = db.execute(dupes.first(
        "SELECT id, coalesce(clean_path, path) FROM images i",
        pg.pending("sign"), limit)).fetchall()
    done, signed = 0, []
    buf = []
    for id_, (pix, shape, n) in imap(_sign_one, [tuple(r) for r in rows], chunksize=16):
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


def _sign_one(r):
    """Pool worker for `fill`. The shared process pool, not the six threads
    this used to run on: they were in the pipeline parent, behind the GIL of
    three other lanes, and signed 16 rows/s against a 2.1M backlog
    (2026-09-23)."""
    try:
        return r[0], signature(r[1])
    except Exception:
        return r[0], ("", "", 0)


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
    # style and artist_text moved off `images` in the redesign - the facets to
    # image_facts (read through image_facets) and the wide text to image_side -
    # so the two cheap column tests became two EXISTS. Both are id-keyed
    # lookups and the surrounding query already picks one row.
    " ORDER BY EXISTS (SELECT 1 FROM image_facts f"
    "   WHERE f.image_id = images.id AND f.attr = 'style') DESC,"
    " EXISTS (SELECT 1 FROM image_side s WHERE s.image_id = images.id"
    "   AND s.artist_text IS NOT NULL AND s.artist_text <> '') DESC,"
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
    return (f"({alias}.shape_sha IS NOT NULL AND ({LOOSE.format(alias + '.id')}"
            f" OR EXISTS (SELECT 1 FROM membership m JOIN groups g"
            f"   ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"
            f"   WHERE m.image_id = {alias}.id AND g.rep = {alias}.id)))")


def member(alias="i"):
    """Rows that inherit rather than earn their facets - `not_inherited`'s
    complement, and *not* its negation: `NOT not_inherited()` also returns the
    unsigned, which are "no family yet", not "a member of one".
    """
    return (f"EXISTS (SELECT 1 FROM membership m JOIN groups g"
            f"  ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"
            f"  WHERE m.image_id = {alias}.id AND g.rep <> {alias}.id)")


# A family's text, read the way its facets are: one stored `merged` caption on
# the rep, nothing copied into a member (entry 17). The rep's caption read as
# the member's own is the other image 87% of the time (§ 14gx), so a recolour
# family reads it with colour words stripped - colour comes from the palette -
# and each member puts in front the wd tags its own tagger gave and the rep's
# did not. Those tags close the whole of what the member's own merge led by on
# content, +0.072 [+0.033, +0.110] on pixel_nouns, for no card; the rep's
# extra tags in the same slot buy +0.002, so it is the member's reading
# (§ 14hb). A tag that names a colour is dropped outright: "green skin" and
# "colored skin" are colour re-read as content, and the lead holds without
# them. A copy has the rep's pixels, so it reads the rep's caption as it is.
#
# The basic colour terms' words as captioners write them, which is
# probes/recolour_caption.py's `colour_words` vocabulary - the one § 14ha/b
# scored - with its shade modifiers ("dark", "light") left in the text.
COLOUR_WORDS = frozenset((
    "beige", "black", "blue", "brown", "cream", "cyan", "gold", "golden", "gray",
    "green", "grey", "lavender", "magenta", "maroon", "navy", "olive", "orange",
    "peach", "pink", "purple", "red", "silver", "tan", "teal", "violet", "white",
    "yellow",
    # hue names the 27 basic terms miss, and nothing else: "rose", "lime",
    # "amber", "bronze" are as often a flower, a fruit or a metal
    "aqua", "aquamarine", "auburn", "azure", "blond", "blonde", "burgundy",
    "cerulean", "chartreuse", "crimson", "fuchsia", "indigo", "khaki", "lilac",
    "mauve", "ochre", "scarlet", "sepia", "turquoise", "vermilion"))
_COLOUR = re.compile(r"\b(" + "|".join(sorted(COLOUR_WORDS, key=len, reverse=True))
                     + r")\b", re.I)


# A colour is cut out with the phrase built around it, not word by word:
# deleting the word alone left "wearing a outfit with and accents" in 50 of
# 500 rep merges. A shade modifier goes with its colour ("light blue"), and
# alone it stays, as the scored filter keeps it. On § 14hb's sample: broken
# text 42% -> 3%, content -0.010 [-0.032, +0.012] against the word filter; an
# LLM rewrite kept a colour in 27% and was no better on content (§ 14hc). A
# spaCy parse was no better again and cut 6x the content words (§ 14hd).
_C = "|".join(sorted(COLOUR_WORDS, key=len, reverse=True))
_SHADE = r"(?:light|dark|pale|bright|deep|muted|vivid|soft|warm|cool|pastel|neon|dull|rich|metallic|dusty|faded|lighter|darker|deeper|brighter|reddish|bluish|greenish|yellowish|pinkish|purplish|brownish|grayish|greyish)"
_ONE = rf"(?:{_SHADE}[\s-]+)*(?:{_C})(?:s|ish)?(?:-(?:colou?red|toned|tinted|hued))?"
_LIST = rf"{_ONE}(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s+and\s+|\s+or\s+|\s*-\s*and\s*-\s*|\s*/\s*|-){_ONE})*"
# longest first: "color" alone would leave "scheme" behind
_NOUNS = r"(?:colou?r\s+schemes?|colou?ring|colou?rs?|tones?|hues?|shades?|palettes?|schemes?|accents?|highlights?|hints?|touch(?:es)?|splash(?:es)?|flecks?|specks?)"
_PHRASES = [(re.compile(p, re.I), r) for p, r in (
    # "in shades of red and blue", "with accents of gold"
    (rf"\s*,?\s*\b(?:in|with|using|featuring)\s+(?:various\s+|different\s+|several\s+)?{_NOUNS}"
     rf"\s+of\s+{_LIST}(?:\s+{_NOUNS})?\b", " \0"),
    # "in red and gold tones", "with a blue palette"
    (rf"\s*,?\s*\b(?:in|with|using|featuring)\s+(?:a\s+|an\s+)?{_LIST}\s+{_NOUNS}\b", " \0"),
    # "a blue-haired girl": the compound goes whole
    (rf"\b{_LIST}-[a-z]+ed\b", "\0"),
    (rf"\b{_LIST}\b", "\0"),
    # the article before a cut agrees with the word now after it - and only
    # there, so "a unicorn" elsewhere is left as the captioner wrote it
    (r"\b([Aa])n?\s+\0\s*(?=[aeio]|u(?!ni|s[aeu]))", r"\1n "),
    (r"\b([Aa])n\s+\0\s*(?![aeiou])", r"\1 "),
    # a colour that was the whole predicate takes its copula with it: "the
    # body is blue, with fins" -> "the body, with fins", not "the body is, with"
    (r"\s*\b(?:and\s+)?(?:is|are|was|were)\s+(?:(?:mostly|mainly|primarily|predominantly"
     r"|entirely|all|also|both|largely)\s+)?\0(?:\s*\0)*(?=\s*(?:[,.;:]|and\b|with\b|$))", ""),
    # and a participle that only said how it was coloured: "foliage rendered
    # in green." - after a copula it stays, or the sentence loses its verb
    (r"(?<!\bis)(?<!\bare)\s*,?\s+(?:rendered|colou?red|painted|tinted|shaded|dyed)\s*(?:(?:in|with)\s+)?\0", "\0"),
    # a colour phrase the cut emptied: "with tones", "and a color scheme",
    # "using a palette of to create" - only where a colour was cut, so "using
    # a limited palette" says what it said (§ 14hd)
    (r"\s*,?\s*\b(?:with|in|using|featuring|and)\s+(?=[^,.;]*\0)(?:a\s+|an\s+)?(?:(?:[\w-]+|\0)\s*){0,3}?"
     r"(?:colou?r\s+)?(?:palette|scheme|gradient|tones|hues|shades)"
     r"(?:\s+(?:of|dominated by)(?:\s+(?:tones|hues|shades|colou?rs))?)?(?:\s*\0)*"
     r"(?=\s*[,.;]|\s+(?:against|on|to|that)\b)", ""),
    (r"\0", ""),
    # what the cut leaves dangling: "with and", "of ,", "and ."
    (r"\b(?:and|or|with|of|in|featuring)\s+(?=(?:and|or)\b|[,.;])", ""),
    (r"\s+(?:accented|highlighted|dominated|tinted)\s+by(?=\s*[,.;])", ""),
    (r"\s+([,.;])", r"\1"),
    (r",\s*(?=[,.;])", ""),
    (r"\b(?:a|an)\s+(?=(?:and|or|with)\b|[,.;])", ""),
)]


# quoted text is what the image reads, and a recolour does not change it:
# 'RED ROCKET' had become ' ROCKET' (§ 14hd)
_QUOTED = re.compile(r"(?<!\w)['\"\u2018\u201c][^'\"\u2019\u201d\n]{1,80}?['\"\u2019\u201d](?!\w)")


def uncoloured(text):
    quoted = [m.group(0) for m in _QUOTED.finditer(text)]
    k = iter(range(len(quoted)))
    text = _QUOTED.sub(lambda m: f"\x01{next(k)}\x01", text)
    for p, r in _PHRASES:
        text = p.sub(r, text)
    text = re.sub("\x01(\\d+)\x01", lambda m: quoted[int(m.group(1))], text)
    return re.sub(r"\s+", " ", text).strip()


def family_text(rep_merge, own_tags, rep_tags):
    """`own tags the rep lacks, minus colour ones. uncoloured(rep merge)`."""
    split = lambda s: [t.strip() for t in (s or "").split(",") if t.strip()]
    other = set(split(rep_tags))
    own = [t for t in split(own_tags)
           if t not in other and not _COLOUR.search(t) and "colo" not in t.lower()]
    return (", ".join(own) + ". " if own else "") + uncoloured(rep_merge)


def captions(db, ids):
    """{id: text} for the ids in a recolour or copy family whose rep has a
    `merged` caption. The rep is in it too: its own tags diff to nothing, so
    in a recolour family it reads its merge uncoloured, like every member.
    One family per image, the same pick as `image_facets`."""
    out = {}
    for i, kind, merge, own, rep in db.execute(
            "SELECT DISTINCT ON (m.image_id) m.image_id, g.kind, rm.text, mt.text, rt.text"
            " FROM membership m JOIN groups g ON g.id = m.group_id"
            "  AND g.kind IN ('copy', 'variant')"
            " JOIN captions rm ON rm.image_id = g.rep AND rm.model = 'merged'"
            " LEFT JOIN captions mt ON mt.image_id = m.image_id AND mt.model = 'wd-tagger'"
            " LEFT JOIN captions rt ON rt.image_id = g.rep AND rt.model = 'wd-tagger'"
            " WHERE m.image_id = ANY(?) ORDER BY m.image_id, g.kind", (list(ids),)):
        out[i] = merge if kind == "copy" else family_text(merge, own, rep)
    return out


def group(db, progress=None):
    """Turn equal signatures into `groups` rows. Returns {kind: n_groups}.

    Two equivalence relations, both exact, so this is a GROUP BY rather than a
    walk over `dupes` - which also means it finds families no perceptual hash
    proposed. Copies are the finer relation, so they are written first and the
    recolour pass only claims images a copy group did not.

    An image can be in several groups of different kinds at once - a cell cut
    from a sprite sheet belongs to that sheet *and* can be a recolour of
    another sheet's cell - which is what `membership` says and what the two
    columns it replaces could not.
    """
    out = {}
    for kind, col in (("copy", "pix_sha"), ("variant", "shape_sha")):
        def reset():
            # this kind only, so a re-run of one pass does not drop the other's
            # memberships. The membership rows go with the group by cascade,
            # where a `variant_id` column had to be cleared first or there was
            # no way left to find the rows pointing at it.
            db.execute("DELETE FROM groups WHERE kind=?", (kind,))

        commit_retry(db, reset)
        # the flat-colour guard again, from the stored colour count rather than
        # from the signature: `signature` only refuses a shape for rows signed
        # after it learned to, and this must hold for the ones already written
        # without re-reading 694k files to fix them.
        fams = db.execute(
            f"SELECT {col} FROM images i WHERE {col} IS NOT NULL"
            f" AND {col} <> '' AND {LOOSE.format('i.id')}"
            f" AND coalesce(true_colors, n_colors) > 1"
            f" GROUP BY 1 HAVING count(*) > 1").fetchall()

        def one(sha):
            gid = db.execute("INSERT INTO groups (kind) VALUES (?) RETURNING id",
                             (kind,)).fetchone()[0]
            # by signature, not by membership: nothing indexed `variant_id`, so
            # the obvious form was a full scan of 694k rows *per family* - and
            # REP_ORDER's `max(cos)` subquery is then a correlated lookup into
            # align for every one of them. Measured 2026-09-03: 999ms against
            # 0.4ms, which is 5.25h of the pass against 8s (docs/measured/README.md
            # § 13c). `idx_pix_sha` and `idx_shape_sha` are what answer it.
            db.execute(
                f"INSERT INTO membership (image_id, group_id)"
                f" SELECT i.id, ? FROM images i WHERE i.{col} = ?"
                f" AND {LOOSE.format('i.id')}"
                f" AND coalesce(i.true_colors, i.n_colors) > 1"
                f" ON CONFLICT DO NOTHING", (gid, sha))
            rep = db.execute(
                f"SELECT id FROM images WHERE {col}=? AND id IN"
                f" (SELECT image_id FROM membership WHERE group_id=?)"
                f"{REP_ORDER} LIMIT 1", (sha, gid)).fetchone()
            db.execute("UPDATE groups SET rep=? WHERE id=?", (rep[0], gid))

        # per batch, not per pass: several writers share this store, and 5,219
        # families in one transaction holds their rows for all of them
        for k in range(0, len(fams), 200):
            batch = fams[k:k + 200]
            commit_retry(db, lambda b=batch: [one(sha) for sha, in b])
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
            f"SELECT {col} FROM images i WHERE id=? AND {LOOSE.format('i.id')}"
            f" AND {col} IS NOT NULL AND {col} <> ''"
            f" AND coalesce(true_colors, n_colors) > 1", (id_,)).fetchone()
        if not r:
            continue           # already claimed - copies are the finer relation
        sha = r[0]
        gid = db.execute(
            "SELECT g.id FROM images i JOIN membership m ON m.image_id = i.id"
            f" JOIN groups g ON g.id = m.group_id AND g.kind = ?"
            f" WHERE i.{col} = ? LIMIT 1", (kind, sha)).fetchone()
        if gid:
            db.execute("INSERT INTO membership (image_id, group_id) VALUES (?,?)"
                       " ON CONFLICT DO NOTHING", (id_, gid[0]))
            return 1
        # no family yet: one forms only if some other loose row shares the
        # signature. A single unmatched image is not a group of one.
        loose = db.execute(
            f"SELECT count(*) FROM images i WHERE {col}=? AND {LOOSE.format('i.id')}"
            f" AND coalesce(true_colors, n_colors) > 1", (sha,)).fetchone()[0]
        if loose < 2:
            continue
        g = db.execute("INSERT INTO groups (kind) VALUES (?) RETURNING id",
                       (kind,)).fetchone()[0]
        db.execute(f"INSERT INTO membership (image_id, group_id)"
                   f" SELECT i.id, ? FROM images i WHERE i.{col} = ?"
                   f" AND {LOOSE.format('i.id')}"
                   f" AND coalesce(i.true_colors, i.n_colors) > 1"
                   f" ON CONFLICT DO NOTHING", (g, sha))
        rep = db.execute(f"SELECT id FROM images WHERE {col}=? AND id IN"
                         f" (SELECT image_id FROM membership WHERE group_id=?)"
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


def crop(path, colours):
    """One of `parts`' parts cut out alone, as (RGB image, box), or None when
    no opaque pixel of `path` wears the colours.

    On black, and that is the choice the rule asks every model-facing cut to
    state: the vectors a crop is matched against were written through
    `convert("RGB")`, where a transparent backdrop is whatever sat under
    alpha=0 - black far more often than not - so black is the backdrop the
    corpus's own cut-out heads and swords were embedded on.
    """
    with Image.open(path) as im:
        a = np.ascontiguousarray(im.convert("RGBA"))
    cols = np.array([int.from_bytes(bytes.fromhex(c[1:]), "little") for c in colours],
                    np.uint32)
    m = np.isin(a.view(np.uint32)[..., 0], cols) & (a[..., 3] > 0)
    if not m.any():
        return None
    ys, xs = np.nonzero(m)
    box = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    a, m = a[box[1]:box[3], box[0]:box[2]], m[box[1]:box[3], box[0]:box[2]]
    # alpha is not a colour: a glow at alpha 80 is shown at 80, not at full
    rgb = a[..., :3] * (a[..., 3:] / 255.0) * m[..., None]
    return Image.fromarray(rgb.round().astype(np.uint8)), box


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


# The retirement edge, not a reason string. `dupe_edges` held a *path* and the
# keeper's id had to be parsed back out of `reason` ("duplicate of 12345")
# because retirement destroyed the id there was to join on. Both sides are ids
# now, so this is two primary-key joins.
AUDIT_PENDING = (
    "SELECT e.a_id, a.path, k.path, e.b_id FROM dupe_edges e"
    " JOIN images a ON a.id = e.a_id JOIN images k ON k.id = e.b_id"
    " WHERE e.origin IN ('dedupe', 'apply') AND e.relation IS NULL")


def audit(db, limit=None, progress=None):
    """Say what each retired duplicate actually was, against the row that kept it.

    `pad dupes --apply` decided this with a cosine that cannot tell a copy from
    a recolour from a different sprite (see the module docstring), so the only
    way to know what the rule took is to look at the files. Resumable on
    `dupe_edges.relation`, and pure CPU.

    Equal `sha256` is answered from the rows first: `pad purge` took the
    retired files, and 40,035 byte-identical pairs were being stamped
    "unreadable now" for want of a file nobody needed to open.

    A keeper that has itself been retired is still auditable now: its row and
    its file are both still there. That is the whole of what `state` bought
    here - it used to leave the edge unjoinable, and 87,714 retirements could
    never be audited at all.
    """
    commit_retry(db, lambda: db.execute(
        "UPDATE dupe_edges e SET relation = 'copy' FROM images a, images k"
        " WHERE a.id = e.a_id AND k.id = e.b_id AND a.sha256 = k.sha256"
        " AND a.sha256 <> ''"       # a missing hash is not an equal one
        " AND e.origin IN ('dedupe', 'apply') AND e.relation IS NULL"))
    sql = AUDIT_PENDING + (f" LIMIT {int(limit)}" if limit else "")
    rows = db.execute(sql).fetchall()
    buf, done = [], 0

    def one(r):
        kind, dpix, _ = relation(r[2], r[1])
        # the undecided half is recorded as what it is - a pair no test can
        # name - with the number /pairs orders it by, rather than as a guess.
        # The number is its own column: inside the string it was 940 distinct
        # relations and a parse for "moved less than x" (todo/done/135)
        if kind:
            return (r[0], r[3]), kind, None
        return (r[0], r[3]), ("moved" if dpix is not None else ""), dpix

    for id_, kind, dpix in tmap(one, rows, workers=6):
        buf.append((kind, dpix, *id_))
        if len(buf) >= CHUNK:
            done += _flush_relations(db, buf)
            buf = []
            if progress:
                progress(done)
    done += _flush_relations(db, buf)
    if progress:
        progress(done)
    return done


def _flush_relations(db, buf):
    commit_retry(db, lambda: db.executemany(
        # by both ids: an image can hold a `dedupe` and an `apply` edge to two
        # different keepers, and keyed on a_id alone the last one's relation
        # was written over both
        "UPDATE dupe_edges SET relation=?, dpix=? WHERE a_id=? AND b_id=?"
        " AND origin IN ('dedupe', 'apply')", buf))
    return len(buf)


def audit_summary(db):
    """[(class, n)] over the retired duplicates, commonest first.

    The third row this used to carry - "unauditable: the keeper was itself
    retired" - is gone, and so is the thing it counted.
    """
    rows = [(r[0], r[1]) for r in db.execute(
        "SELECT CASE WHEN relation = '' THEN 'unreadable now'"
        "            WHEN relation = 'moved' THEN 'no exact answer'"
        "            ELSE relation END k, count(*)"
        " FROM dupe_edges WHERE origin IN ('dedupe', 'apply')"
        " AND relation IS NOT NULL GROUP BY 1 ORDER BY 2 DESC")]
    pending = db.execute(f"SELECT count(*) FROM ({AUDIT_PENDING}) _q").fetchone()[0]
    return rows + [("not audited yet", pending)]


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

    Exact recolours only. A reject's *original* file is what gets signed, where
    a live row's `shape_sha` is of its cleaned one, so a family whose files
    `clean` rescaled is missed: an undercount, never a wrong member.
    """
    from . import db as dbmod
    from .ingest import retire

    out = dbmod.STORE / "recolours.tsv"
    kept = ("SELECT 1 FROM verdicts WHERE image_id = ? AND ok"
            " AND model LIKE 'reject%'")
    if apply:
        n = 0
        for line in out.read_text().splitlines():
            i, reason, path = line.split("\t")
            row = db.execute("SELECT * FROM images WHERE id = ? AND state = 'live'",
                             (int(i),)).fetchone()
            if row is None or db.execute(kept, (int(i),)).fetchone():
                continue
            retire(db, row, f"{reason}: recolour of {path}")
            n += 1
            if n % 500 == 0:
                print(f"\r  retired {n:,}", end="", flush=True)
        print()
        return n
    rejects = db.execute(
        "SELECT path, reason FROM images WHERE state <> 'live' AND"
        f" ({' OR '.join(['reason LIKE ?'] * len(likes))})"
        " AND reason NOT LIKE '%: recolour of %'", list(likes)).fetchall()
    shapes = {}
    for k, ((path, reason), sig) in enumerate(zip(rejects, tmap(_signed, [p for p, _ in rejects]))):
        if sig and sig[1] and sig[2] > 1:
            shapes.setdefault(sig[1], (reason, path))
        if k % 2000 == 0:
            print(f"\r  signed {k:,}/{len(rejects):,} rejects", end="", flush=True)
    print()
    rows = [(i, *shapes[s]) for i, s in db.execute(
                "SELECT id, shape_sha FROM images WHERE state = 'live'"
                " AND shape_sha <> '' AND coalesce(true_colors, n_colors) > 1")
            if s in shapes and not db.execute(kept, (i,)).fetchone()]
    out.write_text("".join(f"{i}\t{r}\t{p}\n" for i, r, p in rows))
    return rows


@functools.lru_cache(maxsize=16)
def _decode(path, _stamp):
    """RGBA array for a path, or None. Cached on (path, mtime, size).

    `relation()` is always called in a loop with one side fixed -
    `ingest.retire_family` proves one image against up to 50 candidates in both
    directions, which decoded that one file 100 times. The stamp is what makes
    caching a path safe: `clean` can rewrite a derived file under the same name.
    """
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGBA"))
    except Exception:
        return None


def _rgba(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return _decode(str(path), (st.st_mtime_ns, st.st_size))


def relation(pa, pb):
    """The exact relation between two image files, or None when there is none.

    ('copy'|'recolour'|'recolour-merged', 0.0, 0.0) when it can be proved, and
    (None, pixels_changed, silhouette_changed) when it cannot - the two
    fractions being what /dupes orders the undecided by. A different canvas is
    ('different canvas', None, None): it may still be a rescaled copy, which is
    a question about the native grid rather than about the colours, and `clean`
    is what answers that.
    """
    A, B = _rgba(pa), _rgba(pb)
    if A is None or B is None:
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
