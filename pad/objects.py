"""The top level of an image's objects: its subject mask split into islands.

A sheet's frames, a lineup's characters and a lone sprite are each a
connected piece of the foreground, so the first level of the object hierarchy
needs no model - the mask is the file's alpha on 3.0M images and the
`bg.student` mask on 2.6M more (`bg:subject`). On 200 images 73% came out as
one piece, sheets and lineups split per figure, and the failures were two
objects touching (a hand holding a pistol), text as a piece of its own, and
the student keeping a noisy backdrop (probes/objects.py). Parts - a head, a
hand - are not islands, so they are not here; this is what the deck at
/label?q=obj scores before a corpus pass is booked.
"""
import numpy as np

# native px: a sword held a pixel off the hand, a floating eye.
# ponytail: one gap at every size, a size-relative one if 128px+ art merges across
GAP = 2
SPECK = 4       # pieces under this many pixels are dust
CARD = "obj:card"


def pieces(fg, gap=GAP, speck=SPECK):
    """Label image of `fg`'s objects: 0 is background, 1 the largest."""
    from scipy import ndimage
    near = ndimage.binary_dilation(fg, iterations=gap) if gap else fg
    lab, n = ndimage.label(near, structure=np.ones((3, 3)))
    lab = np.where(fg, lab, 0)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    keep = np.flatnonzero(size >= speck)
    remap = np.zeros(n + 1, np.int32)
    remap[keep[np.argsort(-size[keep])]] = np.arange(1, len(keep) + 1)
    return remap[lab]


def _dir():
    from .db import STORE
    return STORE / "obj"


def deal(db, per=100, seed=0):
    """Deal /label?q=obj: `per` random pixel-art images of each `bg:subject`
    source, with their pieces stored beside the store as a 16-bit label PNG -
    the student's mask is a model pass, so the card's is computed now. Uniform
    within a source, so each source's right share is a rate, not a stratum."""
    import json
    from PIL import Image
    from . import bg, pg
    from .db import utcnow
    out = _dir()
    out.mkdir(exist_ok=True)
    model, cards = None, []
    for source in ("alpha", "student"):
        rows = db.execute(
            "SELECT i.id, i.clean_path FROM image_facts f JOIN images i ON i.id = f.image_id"
            " WHERE f.attr = ? AND f.source = ? AND i.state = 'live' AND i.clean_path IS NOT NULL"
            " AND hashint4(i.id::int # ?) % 1000 = 0 AND NOT EXISTS (SELECT 1 FROM image_facts c"
            "   WHERE c.image_id = i.id AND c.attr = ?) AND EXISTS (SELECT 1 FROM image_facts m"
            "   WHERE m.image_id = i.id AND m.attr = 'medium:pixel' AND m.conf >= 0.5)"
            " LIMIT ?", (bg.SUBJECT, source, seed, CARD, per)).fetchall()
        for k, (i, path) in enumerate(rows):
            try:
                a = bg.open_rgba(path)
            except Exception:
                continue
            if source == "alpha":
                fg = a[..., 3] > 0
            else:
                model = model or bg.student()
                fg = bg.subject(model, path, a.shape[:2], 512) >= 128
            lab = pieces(fg)
            Image.fromarray(np.minimum(lab, 65535).astype(np.uint16)).save(out / f"{i}.png")
            cards.append((i, {"source": source, "n": int(lab.max()),
                              "frac": round(float(fg.mean()), 3)}))
            if k % 25 == 24:
                print(f"  {source}: {k + 1}/{len(rows)}", flush=True)
    now, order = utcnow(), np.random.default_rng(seed).permutation(len(cards))
    n = db.executemany(pg.FACT_KEEP, [(i, CARD, "probe:pieces", json.dumps(v), float(k), now)
                                      for k, (i, v) in zip(order, cards)]).rowcount
    db.commit()
    return n


def card_png(id_, path):
    """The image and its pieces side by side at one integer NEAREST scale,
    each piece one flat colour over a dimmed copy, the background darkened.
    None when the card was not dealt or the file has changed shape since."""
    import io
    from PIL import Image
    from . import bg
    f = _dir() / f"{id_}.png"
    if not f.exists():
        return None
    lab = np.asarray(Image.open(f)).astype(np.int64)
    a = bg.open_rgba(path)
    if lab.shape != a.shape[:2]:
        return None
    # golden-angle hues, so neighbouring labels never share a colour
    h = (np.arange(lab.max() + 1) * 0.618) % 1
    pal = (np.stack([np.cos(2 * np.pi * (h - t)) for t in (0, 1 / 3, 2 / 3)], 1) * 90 + 150)
    alpha = a[..., 3:4] / 255.0
    base = a[..., :3] * alpha + 40 * (1 - alpha)
    over = np.where(lab[..., None] > 0, 0.3 * base + 0.7 * pal[lab], base / 4)
    k = max(1, min(16, 384 // max(lab.shape)))
    both = np.concatenate([base, np.full((lab.shape[0], max(1, 4 // k), 3), 255), over], 1)
    im = Image.fromarray(both.astype(np.uint8))
    buf = io.BytesIO()
    im.resize((im.width * k, im.height * k), Image.NEAREST).save(buf, "PNG")
    return buf.getvalue()
