"""Does the caption actually describe the image? Grounding, over stored vectors.

The ensemble's failure mode is not disagreement, it is confident invention: a
giant red eye captioned "a red flower", a candle flame captioned "a white hand
with a yellow star". Comparing the captioners' *text* to each other cannot see
this - 96% of the corpus has exactly one captioner, and where there are two
they were both wrong together on the candle. The only referee is the image.

So each source's subject phrase is scored against the image itself, in
SigLIP2's shared space: `cos(emb_image, text_tower(phrase))`. That is one
dot product against a vector that already exists plus one 64-token text
forward - the same trick, and the same cost, as notpix.py.

Measured on the four images that prompted this, against a hand-written correct
subject: the wrong subject scores lower by 0.063 (candle flame), 0.136 (the
eye) and 0.093 (the caterpillar sheet). It does *not* separate "standing
upright" from "on all fours" - SigLIP2 grounds subjects, not poses. That is the
right trade: a wrong subject poisons a generator's conditioning, a wrong pose
is noise in one caption.

The score is a ranking, like notpix: it routes the disagreements to a heavier
model rather than deciding anything on its own.

Calibrated against the ground-truth slice (`captions.model='dataset'`), which
gives both classes for free: an image's own GT caption is a right caption, any
other image's is a wrong one. Right beats wrong with AUC 0.978 on 1500 pixelgpt
sprites and 0.925 on the 144 knownworld ones, and a single absolute cutoff at
cos 0.068-0.077 separates them at 0.92 / 0.85 balanced accuracy. So the score
is not only a ranking: below ~0.06 a caption is more likely wrong than right,
which is a cheap first filter before spending a heavy model on the review queue.
(sprites-5class scores AUC 0.717 on the same test - its "captions" are five
class words, so most drawn negatives are in fact correct. A floor, not a
failure.)

Rank images, never sources. Scored against the 144 knownworld sprites whose
subject is *known*, the ground-truth word ("slash", "cat") loses to Florence's
sentence about the same image on 69% of them, and the mean cos of the two
sources is 0.105 against 0.113. That is verbosity, not accuracy: a longer
phrase fills more of the text tower. Comparing captioners is what
`pad bench caption` is for - it matches a caption against 500 candidate images,
which a one-word truth wins.
"""
import re

import numpy as np

from . import dupes

# Florence-2 opens every caption the same way ("The image is a pixel art
# illustration of ..."). It is constant, so it shifts every score together, but
# it also eats a third of the text tower's 64 tokens before the subject starts.
# Below this cosine a caption is more likely wrong than right: the balanced-
# accuracy optimum of right-vs-wrong over the ground-truth slice is 0.068 on
# pixelgpt and 0.077 on knownworld (AUC 0.978 / 0.925). The lower of the two,
# because this only decides what is worth a human's or a heavier model's time
# and the cost of looking at a correct caption is a glance.
# Confirmed a second way, without the ground-truth slice: content-word overlap
# with what a human said about the image is 0.077 below this, then 0.132, 0.223
# and 0.385 over the bands above it, against a null of 0.029. Monotone, and the
# curve leaves the floor here. (On base SigLIP2's tower at its own 0.068 the
# same bands were 0.042 / 0.090 / 0.161 / 0.230 - monotone too, but flatter.)
GATE = 0.109

# Which text tower turns a phrase into a vector. `emb_image` holds base
# SigLIP2's *image* vectors and `pad finetune --freeze-image` leaves the vision
# tower bit-identical, so "pixel" produces text vectors in the same space and
# needs no re-embed - but every cosine moves, and so does GATE.
#
#   tower     pixelgpt AUC / optimum   knownworld AUC / optimum   GATE
#   siglip2   0.9732 / 0.0583          0.9014 / 0.0732            0.068 (live)
#   pixel     0.9950 / 0.1183          0.9238 / 0.1089            0.109
#
# Switched, in one commit: GATE 0.068 -> 0.109, attrs.ARTIST_GATE 0.10 ->
# 0.148 (measured, see there), neighbors.PENDING's inlined cutoff, and a
# `pad align --redo` over the whole corpus, because every stored cos was
# computed with the other tower and a half-migrated table cannot be compared
# against one threshold. notpix is deliberately *not* part of this: its
# question is "is this pixel art at all", and a tower trained only on pixel-art
# pairs loses on it (AUC 0.6519 -> 0.4820 - a comparison between towers, not a
# score: § 4e showed those negatives are largely pixel art). docs/measured/README.md
# § 4c-e.
MODEL = "pixel"

BOILERPLATE = re.compile(
    r"^\s*(the image (is|shows|depicts|features)|this is|it is)\b[^.]*?\bof\b\s*",
    re.I)


def phrase(model, text):
    """The part of one source's output that names a subject, for the text tower.

    First sentence only: every captioner here names the subject first (that is
    what caption.PROMPT asks for) and then spends three sentences on colours
    and composition, which at 64 tokens would push the subject out entirely.
    The tagger is exempt - it has no sentences, and its whole comma list is
    subject.
    """
    if model == "wd-tagger":
        return text
    first = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return BOILERPLATE.sub("", first).strip() or first


# An image is pending while any *source* of it is unscored, not while the image
# has no row at all. The old "no row at all" test made this stage one-shot: it
# scored whatever existed the moment it ran and never came back, so wd-tagger
# (added after align) was unscored on 5,962 images, and `artist` - written by
# attrs.focus, three stages *later* - had 15 rows in the whole table against
# 21,175 images that have artist_text. The one source attrs trusts above every
# model was structurally the one source align could never see.
# ...which `aligned_at` cannot say by itself, so the stamp is cleared by
# whoever adds a source: `caption.run` and `attrs.focus` both clear it in the
# transaction that writes the caption or the artist text. That is the same
# rule as every other stamp (pg.py § 5) applied backwards - a new *input*
# re-pends the row, where a new output stamps it.
UNSCORED = "aligned_at IS NULL"


def pending(db, limit=None, redo=False, where="true"):
    """Images with an image vector and a source nothing has scored yet."""
    from . import pg

    return db.execute(
        f"SELECT id FROM images i WHERE ({where}) AND "
        + (pg.pending("align") if not redo
           else f"{pg.LIVE} AND embedded_at IS NOT NULL")
        + f" ORDER BY {dupes.last()}"
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()


def sources(db, ids):
    """(image_id, source, phrase) for every scoreable source of these images.

    `artist` is images.artist_text where attrs.focus has kept something; "" is
    a real answer there (the post said nothing about the picture) and simply
    yields no row, which is also what "no artist text at all" does.
    """
    for r in db.execute(
            "SELECT image_id, model, text FROM captions WHERE image_id = ANY(?)"
            " AND model <> 'merged'", (ids,)):
        yield r[0], r[1], phrase(r[1], r[2])
    for r in db.execute(
            "SELECT image_id, artist_text FROM image_side WHERE image_id = ANY(?)"
            " AND artist_text IS NOT NULL AND artist_text <> ''", (ids,)):
        yield r[0], "artist", r[1]


def run(db, limit=None, where="true", batch=2048, redo=False):
    """Score every source of every pending image against the image. Resumable.

    Yields (done, total). One row per (image, source) in `align`; an image with
    no scoreable source at all still gets a NULL-cos row for `none`, because a
    row that scores nothing must still leave the pending set or it stalls every
    stage below this one.
    """
    from . import embed  # pulls torch; keeps `from .align import GATE` cheap

    ids = [r[0] for r in pending(db, limit, redo, where)]
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        want = list(sources(db, chunk))
        # one text forward for the whole batch's phrases, and the identical
        # ones (a tagger that found nothing, a repeated title) encoded once
        uniq = sorted({p for _, _, p in want})
        vecs = dict(zip(uniq, embed.query_text(uniq, MODEL))) if uniq else {}
        img = {r[0]: r[1].to_numpy().astype(np.float32) for r in db.execute(
            "SELECT image_id, v FROM emb_image WHERE image_id = ANY(?)", (chunk,))}
        rows = [(int(i_), src, float(img[i_] @ vecs[p]))
                for i_, src, p in want if i_ in img]
        # the `none` row went with the stamp: it existed only to get a row with
        # nothing to score back *out* of a pending set defined as "has an
        # unscored source". `aligned_at` says that now, in one column rather
        # than in a placeholder row per unscoreable image.
        db.executemany("INSERT INTO align (image_id, source, cos) VALUES (?,?,?)"
                       " ON CONFLICT (image_id, source) DO UPDATE"
                       " SET cos = EXCLUDED.cos", rows)
        # the stamp in the same transaction as the scores it stands for
        db.executemany("UPDATE images SET aligned_at=? WHERE id=?",
                       [(_now(), int(i_)) for i_ in chunk])
        db.commit()
        yield min(i + batch, len(ids)), len(ids)


def _now():
    import datetime
    return datetime.datetime.now(datetime.UTC)
