"""Is this actually pixel art? Zero-shot, over the SigLIP2 vectors we already have.

No new model and no second pass over the files: `emb_image` already holds a
normalised SigLIP2 vector per image, and SigLIP2's text tower puts phrases in
the same space. Scoring an image is then one dot product against a handful of
prompt vectors, so the whole corpus scores in a couple of minutes on the CPU.

The score is `max(cos to a not-pixel-art phrase) - max(cos to a pixel-art
phrase)`: positive means the image looks more like a photo, a 3D screenshot or
a smooth digital painting than like a sprite. It is a ranking, not a verdict —
review the top of it and pick the cutoff, then `pad reject` on the column.

Deliberately not a classifier, and now measured rather than assumed: three
subreddits were scraped as honest negatives and a logistic probe over the same
vectors *loses* to this prompt list on half of them when the whole class is
held out (docs/measured.md § 4e). Fifteen enumerated negatives stay open-set;
a probe trained on three sources knows three. Zero-shot AUC 0.92-0.95 per class.
"""
import numpy as np

from . import embed

# The highest score reached by an image that is certainly pixel art: the whole
# ground-truth slice (19,969 pixelgpt sprites) spans -0.092 to +0.049, against a
# corpus mean of -0.043. A cutoff at or below this retires known-good sprites,
# so it is a floor under any rule written on this column, not a cutoff itself -
# where the real cutoff goes is still a judgement made by looking at the top.
FLOOR = 0.049

# This stage stays on base SigLIP2 and `emb_pixel` is not a candidate for it,
# unlike align (see align.MODEL). Every pair the fine-tune trained on was pixel
# art, so its text tower stopped separating "a photograph" from "a pixel art
# sprite": screenshot-vs-sprite AUC 0.6519 -> 0.4820, and the certainly-pixel-art
# slice drifts positive. Read those two as a comparison and not as scores: § 4e
# showed the negatives behind them are largely pixel art themselves, so the
# ordering survives and the absolute numbers do not. docs/measured.md § 4d-e.

PIXEL = [
    "pixel art", "a pixel art sprite", "a low resolution pixel art character",
    "a pixel art game tile set", "8-bit video game graphics",
    "a pixel art landscape scene", "a sprite sheet of pixel art animation frames",
    "a pixel art user interface", "a colour palette of flat squares",
]
NOT_PIXEL = [
    "a photograph", "a screenshot of a 3D video game",
    "a screenshot of a game engine editor with menus and panels",
    "a screenshot of source code in a text editor", "a smooth digital painting",
    "an anime drawing", "a pencil sketch", "a 3D render", "a photo of a person",
    "a chart or diagram", "a page of text", "a comic page", "a company logo",
    "a screenshot of a website", "a blurry photo of a computer screen",
]


def precision(db, cutoffs=(0.0, 0.02, FLOOR)):
    """Precision of this ranking at each cutoff, from the human review queue.

    The number entry 13 is missing. `FLOOR` is a floor and nothing ever built
    the cutoff above it, because the recall side was measurable from the
    honest-negative scrape (docs/measured.md § 4e) and the precision side needs
    a person: of the images this column flags, how many really are not pixel
    art. `pad browse`'s /label?q=notpix queue writes those verdicts.

    Yields (cutoff, reviewed, negatives, precision) - precision is None until
    something above that cutoff has been reviewed.
    """
    rows = db.execute(
        "SELECT s.notpix, v.ok FROM verdicts v JOIN stats s ON s.image_id ="
        " v.image_id WHERE v.model = 'is_pixel_art' AND s.notpix IS NOT NULL"
    ).fetchall()
    for c in cutoffs:
        seen = [r for r in rows if r[0] >= c]
        neg = sum(1 for r in seen if not r[1])
        yield c, len(seen), neg, (neg / len(seen) if seen else None)


def score_vectors(vecs, pos, neg):
    """(n, 1152) normalised image vectors -> (n,) not-pixel-art score."""
    return (vecs @ neg.T).max(1) - (vecs @ pos.T).max(1)


def run(db, limit=None, where="1", batch=8192, redo=False):
    """Score every embedded image that has no score yet. Yields (done, total)."""
    pos, neg = embed.query_text(PIXEL), embed.query_text(NOT_PIXEL)
    rows = db.execute(
        "SELECT image_id FROM emb_image WHERE image_id IN"
        f" (SELECT id FROM images WHERE {where})"
        + ("" if redo else " AND image_id NOT IN"
                          " (SELECT image_id FROM stats WHERE notpix IS NOT NULL)")
        + (f" LIMIT {int(limit)}" if limit else "")
    ).fetchall()
    ids = [r[0] for r in rows]
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        # read the blobs back by id: vec0 has no way to hand out a filtered scan
        q = ",".join("?" * len(chunk))
        got = db.execute(
            f"SELECT image_id, embedding FROM emb_image WHERE image_id IN ({q})",
            chunk).fetchall()
        vecs = np.stack([np.frombuffer(b, np.float32) for _, b in got])
        s = score_vectors(vecs, pos, neg)
        db.executemany(
            "INSERT INTO stats (image_id, notpix) VALUES (?, ?)"
            " ON CONFLICT(image_id) DO UPDATE SET notpix=excluded.notpix",
            [(int(i_), float(v)) for (i_, _), v in zip(got, s)])
        db.commit()
        yield min(i + batch, len(ids)), len(ids)


# A second ranking for the same review queue, and deliberately not a second
# classifier: `notpix` asks a prompt list what an image looks like, this asks
# what a person already threw away. The two miss different things - the recent
# manual rejects are fractal noise, glitch dumps and colour mush, which no
# phrase in NOT_PIXEL names and which nothing in `features.reject` can see.
#
# It has to embed the rejected files itself: `ingest.retire` drops their
# vectors on the way out and must, because dupes, outliers.isolation and this
# function all read `emb_image` as "the corpus" - an orphan row there would
# make a rejected image its own nearest neighbour forever.
REJECT_ATTR = "reject_like"


def like_rejects(db, reason="manual_review", top=5000, model_name="siglip2",
                 chunk=50_000):
    """Rank kept images by cosine to the nearest rejected one. Yields (done, total).

    The top `top` of that ranking go to `image_probes` (attr `reject_like`,
    conf = the cosine, value = the reason they resemble) - a prediction table
    that already has the per-image primary key this needs, so no column and no
    migration. An absent row means "not a candidate", the convention
    facets.probe already uses.

    A count and not a cosine cutoff, because the cosine does not transfer: over
    486 rejects the corpus sits at p50 0.827 and p99 0.966, so 0.85 names
    403,376 images and 0.95 names 47,030 (docs/measured.md § 14be). The
    ranking is the product; where to stop reading it is a person's call.

    Nothing is retired here. `/images?rejectlike=1` walks it closest first and
    a person presses the reject button, exactly as entry 13 settled it for
    `notpix`.
    """
    import time

    import torch

    from .dupes import vectors

    paths = [r[0] for r in db.execute(
        "SELECT path FROM rejects WHERE reason LIKE ?", (reason,))]
    if not paths:
        return
    qv = embed.images(paths, model_name=model_name)
    ids, v = vectors(db, embed.table_of(model_name))   # honours PAD_DEVICE
    if not len(ids):
        return
    q = torch.from_numpy(qv).to(v.device, v.dtype)
    best = np.empty(len(ids), np.float32)
    for i in range(0, len(ids), chunk):
        best[i:i + chunk] = (v[i:i + chunk] @ q.T).max(1).values.float().cpu().numpy()
        yield min(i + chunk, len(ids)), len(ids)
    keep = np.argsort(-best)[:top]
    now = time.time()
    db.execute("DELETE FROM image_probes WHERE attr = ?", (REJECT_ATTR,))
    db.executemany("INSERT OR REPLACE INTO image_probes VALUES (?,?,?,?,?,?)",
                   [(int(ids[j]), REJECT_ATTR, reason, float(best[j]), model_name, now)
                    for j in keep])
    db.commit()
