"""Subject-length text for a row, read off the stored SigLIP2 vector.

The subject head's noun, then the P(yes) noun head's z-ranked nouns: 0.696 on
the hand-written subject against 0.609 for the merge `attrs` writes without
qwen3-vl, +0.087 [+0.050, +0.122], and 0.032 under one qwen3-vl call
(docs/measured/captioners.md § 14hu). Both heads are frozen in one file,
written by `probes/subject_head.py store`.

It is computed when read and not stored as a `captions` row: every row there
that is not `merged` goes into `attrs.build_prompt`, and a new source clears
`aligned_at`, so storing 5.7M of them would re-pend `align` corpus-wide and
hand the merge a thirteenth-word list as a captioner. The text is two matmuls
of a vector the reader fetches anyway (§ 14iu has the rate).
"""
from functools import lru_cache

import numpy as np

from .db import STORE

HEAD = STORE / "nouns" / "v1.npz"
WORDS = 12   # the length every arm of § 14hu was judged at


@lru_cache(1)
def head():
    return dict(np.load(HEAD))


def text(X, k=WORDS):
    """One string per row of X (stored vectors, unit-norm as stored)."""
    h = head()
    V = h["vocab"]
    # raw logits rank by base rate ("shirt eye ear body" for a mouse);
    # standardised over a gated pool they rank by surprise (§ 14hr)
    top = np.argsort(-((X @ h["W"] + h["b"]) - h["mean"]) / h["std"], axis=1)[:, :k]
    sub = (X @ h["SW"] + h["Sb"]).argmax(1)
    return [" ".join([V[s]] + [V[j] for j in row if j != s][:k - 1]) for s, row in zip(sub, top)]


# `content_tags`' tag arm off the vector. The P(yes) head's sigmoid at 0.35,
# picked on the owner's 5,729 content chips against wd-tagger at its own 0.35:
# precision 0.877 against 0.753, +0.124 [+0.106, +0.143], recall 0.626 against
# 0.534, +0.092 [+0.068, +0.114]. The deck over-samples wd's own calls, so
# wd's recall there is its best case. 12.1 tags a row, and the vector read is
# the cost (probes/noun_tags.py, docs/measured/captioners.md § 14jd).
SOURCE = "nouns:v1"
CUT = 0.35


def tags(X, cut=CUT):
    """[[noun, ...]] per row of X, the head's P(yes) >= cut."""
    from scipy.special import expit
    h = head()
    P = expit(X @ h["W"] + h["b"])
    return [list(h["vocab"][np.flatnonzero(p >= cut)]) for p in P]


def tag_run(db, limit=None, chunk=20_000):
    """The `noun-tags` stage: embedded rows with no tag stamp, as `image_tags`
    rows under SOURCE, a chunk a commit. Yields (done, total)."""
    from . import dupes, pg, suspects
    from .db import utcnow
    ids = [r[0] for r in db.execute(dupes.first(
        "SELECT id FROM images i", pg.pending("noun-tags"), limit)).fetchall()]
    for k in range(0, len(ids), chunk):
        part = ids[k:k + chunk]
        v = suspects.fetch(db, part)
        have = [i for i in part if i in v]
        gone = [i for i in part if i not in v]
        now = utcnow()
        if have:
            db.execute("DELETE FROM image_tags WHERE image_id = ANY(?) AND source = ?",
                       (have, SOURCE))
            db.executemany(
                "INSERT INTO image_tags (image_id, tag, source, at) VALUES (?,?,?,?)",
                [(i, t, SOURCE, now) for i, ts in
                 zip(have, tags(np.stack([v[i] for i in have]).astype(np.float32)))
                 for t in ts])
            db.execute("UPDATE images SET nountag_at = ? WHERE id = ANY(?)", (now, have))
        if gone:
            # stamped embedded with no vector: back to `embed-image`, or the
            # row pends here forever (bg.scene_write's rule)
            db.execute("UPDATE images SET embedded_at = NULL WHERE id = ANY(?)", (gone,))
        db.commit()
        yield min(k + chunk, len(ids)), len(ids)


def captions(db, ids):
    """{id: (source, text)}: what names the subject best among what the row
    has - `qwen3-vl` (0.728), else the noun text (0.696), else `merged` (0.609
    as the backlog gets it), § 14hu's order. `merged` is reached only by a row
    with no vector. Whether a scene row's paragraph is still `merged` is the
    owner's caption deck (todo/139) and not decided here."""
    from .suspects import vectors
    ids = list(ids)

    def stored(model, want):
        return {i: (model, t) for i, t in db.execute(
            "SELECT image_id, text FROM captions WHERE model = ? AND text <> ''"
            " AND image_id = ANY(?)", (model, want))}
    out = stored("qwen3-vl", ids)
    vec = vectors(db, [i for i in ids if i not in out])
    if vec:
        out.update(zip(vec, (("nouns", t) for t in text(np.stack(list(vec.values()))))))
    out.update(stored("merged", [i for i in ids if i not in out]))
    return out
